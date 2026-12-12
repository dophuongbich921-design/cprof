//! External non-pausing CPython 3.12 stack & GIL sampler via `process_vm_readv` + `/proc`.
//! Zero target pause, zero `-X perf`, zero root/sudo required for descendant processes.

use crate::procfs::monotonic_ns;
use cprof_store::StoredPythonSample;
use std::fs;
use std::io::{Read, Seek, SeekFrom};

// Verified CPython 3.12.0 x86_64 offsets (from runtime header probe)
const PYRUNTIME_INTERP_HEAD: usize = 40;
const INTERP_THREADS_HEAD: usize = 72;
const INTERP_GIL_LAST_HOLDER: usize = 1048;
const TSTATE_NEXT: usize = 8;
const TSTATE_CFRAME: usize = 56;
const TSTATE_NATIVE_TID: usize = 144;
const CFRAME_CURRENT_FRAME: usize = 0;
const FRAME_CODE: usize = 0;
const FRAME_PREVIOUS: usize = 8;
const FRAME_OWNER: usize = 70;
const CODE_FIRSTLINENO: usize = 68;
const CODE_FILENAME: usize = 112;
const CODE_NAME: usize = 120;
const CODE_QUALNAME: usize = 128;

fn vm_read(pid: u32, remote_addr: usize, buf: &mut [u8]) -> bool {
    if remote_addr < 0x10000 || remote_addr >= 0x0000_8000_0000_0000 {
        return false;
    }
    let local = libc::iovec {
        iov_base: buf.as_mut_ptr() as *mut libc::c_void,
        iov_len: buf.len(),
    };
    let remote = libc::iovec {
        iov_base: remote_addr as *mut libc::c_void,
        iov_len: buf.len(),
    };
    let n = unsafe { libc::process_vm_readv(pid as libc::pid_t, &local, 1, &remote, 1, 0) };
    n == buf.len() as isize
}

fn read_u64(pid: u32, addr: usize) -> Option<u64> {
    let mut b = [0u8; 8];
    if vm_read(pid, addr, &mut b) {
        Some(u64::from_ne_bytes(b))
    } else {
        None
    }
}

fn read_i32(pid: u32, addr: usize) -> Option<i32> {
    let mut b = [0u8; 4];
    if vm_read(pid, addr, &mut b) {
        Some(i32::from_ne_bytes(b))
    } else {
        None
    }
}

fn read_u32(pid: u32, addr: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    if vm_read(pid, addr, &mut b) {
        Some(u32::from_ne_bytes(b))
    } else {
        None
    }
}

fn read_py_unicode(pid: u32, obj_addr: usize) -> Option<String> {
    let mut hdr = [0u8; 56];
    if !vm_read(pid, obj_addr, &mut hdr) {
        return None;
    }
    let length = i64::from_ne_bytes(hdr[16..24].try_into().ok()?);
    if length <= 0 || length > 1024 {
        return None;
    }
    let state = u32::from_ne_bytes(hdr[32..36].try_into().ok()?);
    let kind = (state >> 2) & 0x7;
    let compact = (state >> 5) & 0x1;
    let ascii = (state >> 6) & 0x1;
    if kind != 1 || compact == 0 {
        return None;
    }
    let data_addr = obj_addr + if ascii != 0 { 40 } else { 56 };
    let mut data = vec![0u8; length as usize];
    if !vm_read(pid, data_addr, &mut data) {
        return None;
    }
    Some(String::from_utf8_lossy(&data).into_owned())
}

/// Minimal ELF64 parser to resolve `_PyRuntime` virtual address in python binary or libpython.
fn find_elf_symbol_vaddr(path: &str, sym_name: &str) -> Option<(u64, u64)> {
    let mut f = fs::File::open(path).ok()?;
    let mut ehdr = [0u8; 64];
    f.read_exact(&mut ehdr).ok()?;
    if &ehdr[0..4] != b"\x7fELF" || ehdr[4] != 2 {
        return None;
    }
    let e_type = u16::from_le_bytes(ehdr[16..18].try_into().ok()?);
    let e_phoff = u64::from_le_bytes(ehdr[32..40].try_into().ok()?);
    let e_shoff = u64::from_le_bytes(ehdr[40..48].try_into().ok()?);
    let e_phentsize = u16::from_le_bytes(ehdr[54..56].try_into().ok()?) as u64;
    let e_phnum = u16::from_le_bytes(ehdr[56..58].try_into().ok()?) as u64;
    let e_shentsize = u16::from_le_bytes(ehdr[58..60].try_into().ok()?) as u64;
    let e_shnum = u16::from_le_bytes(ehdr[60..62].try_into().ok()?) as u64;

    // Find lowest PT_LOAD p_vaddr - p_offset for PIE/shared base calculation
    let mut load_bias = 0u64;
    if e_type == 3 {
        // ET_DYN (PIE or shared lib)
        for i in 0..e_phnum {
            let mut ph = [0u8; 56];
            f.seek(SeekFrom::Start(e_phoff + i * e_phentsize)).ok()?;
            f.read_exact(&mut ph).ok()?;
            let p_type = u32::from_le_bytes(ph[0..4].try_into().ok()?);
            if p_type == 1 {
                let p_offset = u64::from_le_bytes(ph[8..16].try_into().ok()?);
                let p_vaddr = u64::from_le_bytes(ph[16..24].try_into().ok()?);
                load_bias = p_vaddr.saturating_sub(p_offset);
                break;
            }
        }
    }

    if e_shoff == 0 || e_shnum == 0 {
        return None;
    }
    let mut shdrs = Vec::with_capacity(e_shnum as usize);
    for i in 0..e_shnum {
        let mut sh = [0u8; 64];
        f.seek(SeekFrom::Start(e_shoff + i * e_shentsize)).ok()?;
        f.read_exact(&mut sh).ok()?;
        shdrs.push(sh);
    }

    for sh in &shdrs {
        let sh_type = u32::from_le_bytes(sh[4..8].try_into().ok()?);
        if sh_type != 2 && sh_type != 11 {
            // SHT_SYMTAB (2) or SHT_DYNSYM (11)
            continue;
        }
        let sh_offset = u64::from_le_bytes(sh[24..32].try_into().ok()?);
        let sh_size = u64::from_le_bytes(sh[32..40].try_into().ok()?);
        let sh_link = u32::from_le_bytes(sh[40..44].try_into().ok()?) as usize;
        let sh_entsize = u64::from_le_bytes(sh[56..64].try_into().ok()?).max(24);
        if sh_link >= shdrs.len() {
            continue;
        }
        let str_off = u64::from_le_bytes(shdrs[sh_link][24..32].try_into().ok()?);
        let str_size = u64::from_le_bytes(shdrs[sh_link][32..40].try_into().ok()?);
        let mut strtab = vec![0u8; str_size as usize];
        f.seek(SeekFrom::Start(str_off)).ok()?;
        f.read_exact(&mut strtab).ok()?;

        let mut symtab = vec![0u8; sh_size as usize];
        f.seek(SeekFrom::Start(sh_offset)).ok()?;
        f.read_exact(&mut symtab).ok()?;

        for chunk in symtab.chunks_exact(sh_entsize as usize) {
            let st_name = u32::from_le_bytes(chunk[0..4].try_into().ok()?) as usize;
            let st_value = u64::from_le_bytes(chunk[8..16].try_into().ok()?);
            if st_value == 0 || st_name >= strtab.len() {
                continue;
            }
            let end = strtab[st_name..].iter().position(|&b| b == 0).unwrap_or(0);
            if let Ok(name) = std::str::from_utf8(&strtab[st_name..st_name + end]) {
                if name == sym_name {
                    return Some((st_value, if e_type == 3 { load_bias } else { u64::MAX }));
                }
            }
        }
    }
    None
}

pub fn resolve_pyruntime_addr(pid: u32) -> Option<usize> {
    let maps = fs::read_to_string(format!("/proc/{}/maps", pid)).ok()?;
    let mut seen = std::collections::HashSet::new();
    for line in maps.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 6 {
            continue;
        }
        let path = parts[5];
        if !(path.contains("python") || path.contains("libpython")) || !seen.insert(path.to_string()) {
            continue;
        }
        let range: Vec<&str> = parts[0].split('-').collect();
        let base = u64::from_str_radix(range.first()?, 16).ok()?;
        let offset = u64::from_str_radix(parts[2], 16).ok()?;
        if let Some((sym_vaddr, bias)) = find_elf_symbol_vaddr(path, "_PyRuntime") {
            let addr = if bias == u64::MAX {
                sym_vaddr
            } else {
                base.saturating_sub(offset).saturating_add(sym_vaddr.saturating_sub(bias))
            };
            return Some(addr as usize);
        }
    }
    None
}

fn read_blocked_syscall(pid: u32, tid: u32) -> Option<String> {
    let text = fs::read_to_string(format!("/proc/{}/task/{}/syscall", pid, tid)).ok()?;
    let first = text.split_whitespace().next()?;
    if first == "running" {
        return None;
    }
    let nr = first.parse::<i64>().ok()?;
    let name = match nr {
        0 => "read",
        1 => "write",
        7 => "poll",
        16 => "ioctl",
        35 => "nanosleep",
        202 => "futex",
        230 => "clock_nanosleep",
        232 => "epoll_wait",
        281 => "epoll_pwait",
        _ => return Some(format!("syscall#{}", nr)),
    };
    Some(name.to_string())
}

fn short_path(p: &str) -> &str {
    let mut slashes = 0;
    for (i, c) in p.char_indices().rev() {
        if c == '/' {
            slashes += 1;
            if slashes == 2 {
                return &p[i + 1..];
            }
        }
    }
    p
}

pub struct ExternalPythonSampler {
    pid: u32,
    pyruntime_addr: usize,
}

impl ExternalPythonSampler {
    pub fn attach(pid: u32) -> Option<Self> {
        let pyruntime_addr = resolve_pyruntime_addr(pid)?;
        Some(Self { pid, pyruntime_addr })
    }

    pub fn sample_once(&self) -> (Vec<StoredPythonSample>, u64) {
        let mut out = Vec::new();
        let mut lost = 0u64;
        let ts = monotonic_ns();

        let Some(interp) = read_u64(self.pid, self.pyruntime_addr + PYRUNTIME_INTERP_HEAD) else {
            return (out, 1);
        };
        if interp == 0 {
            return (out, 0);
        }
        let gil_holder = read_u64(self.pid, interp as usize + INTERP_GIL_LAST_HOLDER).unwrap_or(0);
        let mut tstate = read_u64(self.pid, interp as usize + INTERP_THREADS_HEAD).unwrap_or(0);

        let mut threads_seen = 0;
        while tstate != 0 && threads_seen < 64 {
            threads_seen += 1;
            let native_tid = read_u32(self.pid, tstate as usize + TSTATE_NATIVE_TID).unwrap_or(0);
            let gil_held = tstate == gil_holder;
            let cframe = read_u64(self.pid, tstate as usize + TSTATE_CFRAME).unwrap_or(0);
            let mut frame = if cframe != 0 {
                read_u64(self.pid, cframe as usize + CFRAME_CURRENT_FRAME).unwrap_or(0)
            } else {
                0
            };

            let mut frames = Vec::new();
            let mut depth = 0;
            while frame != 0 && depth < 16 && frames.len() < 6 {
                depth += 1;
                let mut fbuf = [0u8; 72];
                if !vm_read(self.pid, frame as usize, &mut fbuf) {
                    lost += 1;
                    break;
                }
                let f_code = u64::from_ne_bytes(fbuf[FRAME_CODE..FRAME_CODE + 8].try_into().unwrap());
                let prev = u64::from_ne_bytes(fbuf[FRAME_PREVIOUS..FRAME_PREVIOUS + 8].try_into().unwrap());
                let owner = fbuf[FRAME_OWNER] as i8;
                if owner != 3 && f_code != 0 {
                    if let (Some(fn_ptr), Some(qn_ptr), Some(line)) = (
                        read_u64(self.pid, f_code as usize + CODE_FILENAME),
                        read_u64(self.pid, f_code as usize + CODE_QUALNAME)
                            .or_else(|| read_u64(self.pid, f_code as usize + CODE_NAME)),
                        read_i32(self.pid, f_code as usize + CODE_FIRSTLINENO),
                    ) {
                        if let (Some(fname), Some(qname)) = (
                            read_py_unicode(self.pid, fn_ptr as usize),
                            read_py_unicode(self.pid, qn_ptr as usize),
                        ) {
                            frames.push(format!("{}:{}:{}", short_path(&fname), line, qname));
                        }
                    }
                }
                frame = prev;
            }

            if !frames.is_empty() {
                let blocked = if native_tid != 0 {
                    read_blocked_syscall(self.pid, native_tid)
                } else {
                    None
                };
                out.push(StoredPythonSample {
                    timestamp_ns: ts,
                    pid: self.pid,
                    tid: native_tid,
                    gil_held,
                    blocked_syscall: blocked,
                    stack: frames.join(" <- "),
                });
            }
            tstate = read_u64(self.pid, tstate as usize + TSTATE_NEXT).unwrap_or(0);
        }

        (out, lost)
    }
}
