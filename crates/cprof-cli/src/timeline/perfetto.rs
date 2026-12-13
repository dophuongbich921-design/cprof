use super::Timeline;
use anyhow::Result;
use prost::Message;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::io::Write;

#[derive(Message)]
struct Trace {
    #[prost(message, repeated, tag = "1")]
    packet: Vec<Packet>,
}

#[derive(Message)]
struct Packet {
    #[prost(uint64, optional, tag = "8")]
    timestamp: Option<u64>,
    #[prost(uint32, tag = "10")]
    trusted_packet_sequence_id: u32,
    #[prost(message, optional, tag = "11")]
    track_event: Option<TrackEvent>,
    #[prost(message, optional, tag = "12")]
    interned_data: Option<InternedData>,
    #[prost(uint32, tag = "13")]
    sequence_flags: u32,
    #[prost(message, optional, tag = "60")]
    track_descriptor: Option<Descriptor>,
}

#[derive(Message)]
struct Descriptor {
    #[prost(uint64, tag = "1")]
    uuid: u64,
    #[prost(string, tag = "2")]
    name: String,
    #[prost(message, optional, tag = "3")]
    process: Option<Process>,
    #[prost(uint64, tag = "5")]
    parent_uuid: u64,
}

#[derive(Message)]
struct Process {
    #[prost(int32, tag = "1")]
    pid: i32,
    #[prost(string, tag = "6")]
    process_name: String,
}

#[derive(Message)]
struct TrackEvent {
    #[prost(uint64, repeated, packed = "false", tag = "3")]
    category_iids: Vec<u64>,
    #[prost(message, repeated, tag = "4")]
    debug_annotations: Vec<Annotation>,
    #[prost(uint32, tag = "9")]
    event_type: u32,
    #[prost(uint64, tag = "10")]
    name_iid: u64,
    #[prost(uint64, tag = "11")]
    track_uuid: u64,
}

const SLICE_BEGIN: u32 = 1;
const SLICE_END: u32 = 2;
const INSTANT: u32 = 3;
const INCREMENTAL_STATE_CLEARED: u32 = 1;
const NEEDS_INCREMENTAL_STATE: u32 = 2;

#[derive(Message)]
struct Annotation {
    #[prost(uint64, tag = "1")]
    name_iid: u64,
    #[prost(uint64, optional, tag = "3")]
    uint_value: Option<u64>,
    #[prost(uint64, tag = "17")]
    string_value_iid: u64,
}

#[derive(Message)]
struct InternedData {
    #[prost(message, repeated, tag = "1")]
    categories: Vec<Entry>,
    #[prost(message, repeated, tag = "2")]
    names: Vec<Entry>,
    #[prost(message, repeated, tag = "3")]
    keys: Vec<Entry>,
    #[prost(message, repeated, tag = "29")]
    values: Vec<Entry>,
}

#[derive(Message)]
struct Entry {
    #[prost(uint64, tag = "1")]
    iid: u64,
    #[prost(string, tag = "2")]
    text: String,
}

#[derive(Default)]
struct Dictionary(HashMap<String, u64>);

impl Dictionary {
    fn intern(&mut self, text: &str, pending: &mut Vec<Entry>) -> u64 {
        if let Some(&iid) = self.0.get(text) {
            return iid;
        }
        let iid = self.0.len() as u64 + 1;
        self.0.insert(text.into(), iid);
        pending.push(Entry {
            iid,
            text: text.into(),
        });
        iid
    }
}

pub(super) fn write(timeline: &Timeline, writer: &mut impl Write) -> Result<()> {
    let mut buffer = Vec::new();
    let mut trace = Trace::default();
    let mut emit = |mut packet: Packet| -> Result<()> {
        packet.trusted_packet_sequence_id = 1;
        trace.packet.push(packet);
        trace.encode(&mut buffer)?;
        writer.write_all(&buffer)?;
        buffer.clear();
        trace.packet.clear();
        Ok(())
    };
    emit(Packet {
        sequence_flags: INCREMENTAL_STATE_CLEARED,
        ..Default::default()
    })?;
    let process_uuid = |pid: u32| (1u64 << 32) + pid as u64;
    for pid in timeline.pids() {
        emit(Packet {
            track_descriptor: Some(Descriptor {
                uuid: process_uuid(pid),
                process: Some(Process {
                    pid: pid as i32,
                    process_name: format!("PID {pid}"),
                }),
                ..Default::default()
            }),
            ..Default::default()
        })?;
    }
    for (index, track) in timeline.tracks.iter().enumerate() {
        emit(Packet {
            track_descriptor: Some(Descriptor {
                uuid: index as u64 + 1,
                parent_uuid: process_uuid(track.pid),
                name: track.name.clone(),
                ..Default::default()
            }),
            ..Default::default()
        })?;
    }
    let mut names = Dictionary::default();
    let mut categories = Dictionary::default();
    let mut keys = Dictionary::default();
    let mut values = Dictionary::default();
    let mut endings = BinaryHeap::new();
    for next in timeline.events.iter().map(Some).chain([None]) {
        let until = next.map_or(u64::MAX, |span| span.start);
        while let Some(&Reverse((end, track_uuid))) = endings.peek() {
            if end > until {
                break;
            }
            endings.pop();
            emit(Packet {
                timestamp: Some(end),
                track_event: Some(TrackEvent {
                    track_uuid,
                    event_type: SLICE_END,
                    ..Default::default()
                }),
                ..Default::default()
            })?;
        }
        let Some(span) = next else { break };
        let label = &timeline.labels[span.label];
        let track_uuid = span.track as u64 + 1;
        let mut pending = InternedData::default();
        let mut event = TrackEvent {
            track_uuid,
            event_type: if span.duration == 0 {
                INSTANT
            } else {
                SLICE_BEGIN
            },
            name_iid: names.intern(&label.name, &mut pending.names),
            category_iids: vec![categories.intern(label.category, &mut pending.categories)],
            ..Default::default()
        };
        timeline.arguments(span, |key, value| {
            let mut annotation = Annotation {
                name_iid: keys.intern(key, &mut pending.keys),
                uint_value: value.as_u64(),
                ..Default::default()
            };
            if annotation.uint_value.is_none() {
                annotation.string_value_iid = match value.as_str() {
                    Some(text) => values.intern(text, &mut pending.values),
                    None => values.intern(&value.to_string(), &mut pending.values),
                };
            }
            event.debug_annotations.push(annotation);
        });
        emit(Packet {
            timestamp: Some(span.start),
            track_event: Some(event),
            sequence_flags: NEEDS_INCREMENTAL_STATE,
            interned_data: (pending.encoded_len() != 0).then_some(pending),
            ..Default::default()
        })?;
        if span.duration > 0 {
            endings.push(Reverse((span.start + span.duration, track_uuid)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::Options;
    use cprof_store::{StoredEvent, TraceStore, EVENT_KERNEL};

    #[test]
    fn emits_sorted_slices_and_interns_names_once() {
        let trace = std::env::temp_dir().join(format!("cprof-perfetto-{}.db", std::process::id()));
        let mut store = TraceStore::create(&trace).unwrap();
        store.insert_strings(10, &[(1, "kernel".into())]).unwrap();
        let event = StoredEvent {
            pid: 10,
            kind: EVENT_KERNEL,
            name_id: 1,
            seq: 1,
            start_ns: 100,
            end_ns: 150,
            ..Default::default()
        };
        store
            .insert_events(&[
                event.clone(),
                StoredEvent {
                    seq: 2,
                    start_ns: 110,
                    end_ns: 120,
                    ..event.clone()
                },
                StoredEvent {
                    seq: 3,
                    start_ns: 120,
                    end_ns: 130,
                    ..event
                },
            ])
            .unwrap();
        drop(store);
        let timeline = Timeline::load(&Options {
            trace: trace.clone(),
            out: None,
            pid: vec![],
            gpu_only: false,
            comm_regex: "nccl".into(),
        })
        .unwrap();
        std::fs::remove_file(trace).unwrap();
        let mut data = Vec::new();
        write(&timeline, &mut data).unwrap();
        let packets = Trace::decode(data.as_slice()).unwrap().packet;
        let names: Vec<_> = packets
            .iter()
            .filter_map(|packet| packet.interned_data.as_ref())
            .flat_map(|table| &table.names)
            .collect();
        assert_eq!(names.len(), 1);
        assert_eq!(names[0].text, "kernel");
        let slices: Vec<_> = packets
            .iter()
            .filter_map(|packet| {
                let event = packet.track_event.as_ref()?;
                Some((
                    packet.timestamp.unwrap(),
                    event.event_type,
                    event.track_uuid,
                ))
            })
            .collect();
        assert_eq!(
            slices,
            [
                (0, SLICE_BEGIN, 1),
                (10, SLICE_BEGIN, 2),
                (20, SLICE_END, 2),
                (20, SLICE_BEGIN, 2),
                (30, SLICE_END, 2),
                (50, SLICE_END, 1)
            ]
        );
    }
}
