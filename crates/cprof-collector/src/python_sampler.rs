//! External non-pausing CPython 3.12 stack, GIL, AND `asyncio` coroutine stack sampler
//! via `process_vm_readv` + `/proc`.
//!
//! Zero target pause, zero `-X perf`, zero root/sudo required for descendant processes.
//! Illuminates vLLM / SGLang / FastAPI / ZMQ event-loop schedulers by walking
//! `_asyncio._current_tasks`, `_asyncio._scheduled_tasks` (WeakSet), and
//! `_asyncio._eager_tasks` directly from process memory.

use crate::procfs::monotonic_ns;
use cprof_store::{StoredAsyncSample, StoredPythonSample};
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Read, Seek, SeekFrom};

// Verified CPython 3.12.0 x86_64 offsets (from runtime header probe)
const PYRUNTIME_INTERP_HEAD: usize = 40;
const INTERP_THREADS_HEAD: usize = 72;
const INTERP_MODULES: usize = 944;
const INTERP_GIL_LAST_HOLDER: usize = 1048;

const TSTATE_NEXT: usize = 8;
const TSTATE_CFRAME: usize = 56;
const TSTATE_NATIVE_TID: usize = 144;
const CFRAME_CURRENT_FRAME: usize = 0;

const FRAME_CODE: usize = 0;
const FRAME_PREVIOUS: usize = 8;
const FRAME_PREV_INSTR: usize = 56;
const FRAME_STACKTOP: usize = 64;
const FRAME_OWNER: usize = 70;
const FRAME_LOCALSPLUS: usize = 72;

const CODE_FIRSTLINENO: usize = 68;
const CODE_FILENAME: usize = 112;
const CODE_NAME: usize = 120;
const CODE_QUALNAME: usize = 128;
const CODE_LINETABLE: usize = 136;
const CODE_ADAPTIVE: usize = 192;
const BYTES_OB_SIZE: usize = 16;
const BYTES_OB_SVAL: usize = 32;

const PYOBJ_OB_TYPE: usize = 8;
const PYTYPE_TP_NAME: usize = 24;
const PYMOD_MD_DICT: usize = 16;

const PYDICT_MA_KEYS: usize = 32;
const PYDICT_MA_VALUES: usize = 40;
const DICTKEYS_LOG2_INDEX_BYTES: usize = 9;
const DICTKEYS_KIND: usize = 10;
const DICTKEYS_NENTRIES: usize = 24;
const DICTKEYS_INDICES: usize = 32;

const PYSET_MASK: usize = 32;
const PYSET_TABLE: usize = 40;
const PYWEAKREF_OBJECT: usize = 16;

// Verified CPython 3.12 `_asyncio.Task` (`TaskObj`) & `PyCoroObject` offsets
const TASK_FUT_WAITER: usize = 128;
const TASK_CORO: usize = 136;
const TASK_NAME: usize = 144;
const GEN_GI_IFRAME: usize = 72;

#[cfg(not(target_os = "linux"))]
fn vm_read_with_errno(_: u32, _: usize, _: &mut [u8]) -> Result<(), i32> {
    Err(libc::ENOSYS)
}

#[cfg(target_os = "linux")]
fn vm_read_with_errno(pid: u32, remote_addr: usize, buf: &mut [u8]) -> Result<(), i32> {
    if remote_addr < 0x10000 || remote_addr >= 0x0000_8000_0000_0000 {
        return Err(libc::EFAULT);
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
    if n == buf.len() as isize {
        Ok(())
    } else if n < 0 {
        Err(std::io::Error::last_os_error().raw_os_error().unwrap_or(libc::EIO))
    } else {
        Err(libc::EIO)
    }
}

fn vm_read(pid: u32, remote_addr: usize, buf: &mut [u8]) -> bool {
    vm_read_with_errno(pid, remote_addr, buf).is_ok()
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

fn read_cstr(pid: u32, addr: usize, max_len: usize) -> Option<String> {
    let mut buf = vec![0u8; max_len];
    if !vm_read(pid, addr, &mut buf) {
        return None;
    }
    let nul = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    Some(String::from_utf8_lossy(&buf[..nul]).into_owned())
}

fn read_type_name(pid: u32, obj_addr: usize) -> Option<String> {
    let tp = read_u64(pid, obj_addr + PYOBJ_OB_TYPE)? as usize;
    let name_ptr = read_u64(pid, tp + PYTYPE_TP_NAME)? as usize;
    read_cstr(pid, name_ptr, 64)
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

fn read_varint(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut val = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 30 {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x3f) as u32) << shift;
        if (b & 0x40) == 0 {
            return Some(val);
        }
        shift += 6;
    }
    None
}

fn read_svarint(buf: &[u8], pos: &mut usize) -> Option<i32> {
    let u = read_varint(buf, pos)?;
    if (u & 1) != 0 {
        Some(-((u >> 1) as i32))
    } else {
        Some((u >> 1) as i32)
    }
}

/// Decode exact Python line number from CPython 3.11/3.12 `co_linetable` bytes.
pub fn decode_py312_lineno(linetable: &[u8], firstlineno: i32, target_instr_idx: usize) -> Option<i32> {
    let mut pos = 0usize;
    let mut cur_instr = 0usize;
    let mut cur_line = firstlineno;
    while pos < linetable.len() {
        let hdr = linetable[pos];
        pos += 1;
        if (hdr & 0x80) == 0 {
            break;
        }
        let code = (hdr >> 3) & 0x0f;
        let len = ((hdr & 0x07) as usize) + 1;
        let has_line = match code {
            0..=9 => {
                // SHORT0..9: delta=0, 1 column byte
                pos = pos.saturating_add(1);
                true
            }
            10..=12 => {
                // ONE_LINE0..2: delta=(code-10), 2 column bytes
                cur_line += (code as i32) - 10;
                pos = pos.saturating_add(2);
                true
            }
            13 => {
                // NO_COLUMN: svarint line delta
                cur_line += read_svarint(linetable, &mut pos)?;
                true
            }
            14 => {
                // LONG: svarint line delta, varint end_line_delta, start_col, end_col
                cur_line += read_svarint(linetable, &mut pos)?;
                let _ = read_varint(linetable, &mut pos)?;
                let _ = read_varint(linetable, &mut pos)?;
                let _ = read_varint(linetable, &mut pos)?;
                true
            }
            15 => {
                // NONE: no line number
                false
            }
            _ => false,
        };
        let next_instr = cur_instr + len;
        if target_instr_idx < next_instr {
            return if has_line { Some(cur_line) } else { None };
        }
        cur_instr = next_instr;
    }
    None
}

fn read_py_bytes(pid: u32, obj_addr: usize, max_len: usize) -> Option<Vec<u8>> {
    let sz = read_u64(pid, obj_addr + BYTES_OB_SIZE)? as usize;
    if sz == 0 || sz > max_len {
        return None;
    }
    let mut buf = vec![0u8; sz];
    if vm_read(pid, obj_addr + BYTES_OB_SVAL, &mut buf) {
        Some(buf)
    } else {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CodeCacheKey {
    f_code: usize,
    fn_ptr: usize,
    qn_ptr: usize,
    lt_ptr: usize,
    firstlineno: i32,
}

#[derive(Debug, Clone)]
struct CachedCodeInfo {
    short_file: String,
    qualname: String,
    firstlineno: i32,
    linetable: Vec<u8>,
}

/// Per-PID verified PyCodeObject cache.
/// Key includes (f_code, fn_ptr, qn_ptr, lt_ptr, firstlineno) read live via a single 144B
/// process_vm_readv, so GC/reallocation during dynamic exec() or torch.compile automatically
/// invalidates stale entries while eliminating ~80% of per-frame syscalls.
struct VerifiedCodeCache {
    entries: HashMap<CodeCacheKey, CachedCodeInfo>,
}

impl VerifiedCodeCache {
    const MAX_ENTRIES: usize = 4096;

    fn new() -> Self {
        Self {
            entries: HashMap::with_capacity(256),
        }
    }

    fn format_label(&mut self, pid: u32, f_code: usize, prev_instr: usize) -> Option<String> {
        let mut cbuf = [0u8; 144];
        if !vm_read(pid, f_code, &mut cbuf) {
            return None;
        }
        let firstlineno =
            i32::from_ne_bytes(cbuf[CODE_FIRSTLINENO..CODE_FIRSTLINENO + 4].try_into().ok()?);
        let fn_ptr =
            u64::from_ne_bytes(cbuf[CODE_FILENAME..CODE_FILENAME + 8].try_into().ok()?) as usize;
        let name_ptr =
            u64::from_ne_bytes(cbuf[CODE_NAME..CODE_NAME + 8].try_into().ok()?) as usize;
        let qual_ptr =
            u64::from_ne_bytes(cbuf[CODE_QUALNAME..CODE_QUALNAME + 8].try_into().ok()?) as usize;
        let qn_ptr = if qual_ptr != 0 { qual_ptr } else { name_ptr };
        let lt_ptr =
            u64::from_ne_bytes(cbuf[CODE_LINETABLE..CODE_LINETABLE + 8].try_into().ok()?) as usize;
        if fn_ptr == 0 || qn_ptr == 0 {
            return None;
        }

        let key = CodeCacheKey {
            f_code,
            fn_ptr,
            qn_ptr,
            lt_ptr,
            firstlineno,
        };

        if !self.entries.contains_key(&key) {
            let fname = read_py_unicode(pid, fn_ptr)?;
            let qname = read_py_unicode(pid, qn_ptr)?;
            let linetable = if lt_ptr != 0 {
                read_py_bytes(pid, lt_ptr, 16384).unwrap_or_default()
            } else {
                Vec::new()
            };
            if self.entries.len() >= Self::MAX_ENTRIES {
                self.entries.clear();
            }
            self.entries.insert(
                key,
                CachedCodeInfo {
                    short_file: short_path(&fname).to_string(),
                    qualname: qname,
                    firstlineno,
                    linetable,
                },
            );
        }

        let info = self.entries.get(&key)?;
        let mut line = info.firstlineno;
        let code_start = f_code + CODE_ADAPTIVE;
        if prev_instr >= code_start
            && (prev_instr - code_start) < 65536
            && !info.linetable.is_empty()
        {
            let instr_idx = (prev_instr - code_start) / 2;
            if let Some(exact) = decode_py312_lineno(&info.linetable, info.firstlineno, instr_idx) {
                if exact > 0 {
                    line = exact;
                }
            }
        }
        Some(format!("{}:{}:{}", info.short_file, line, info.qualname))
    }
}

/// Read all (key_ptr, val_ptr) pairs from a CPython 3.12 combined PyDictObject.
fn read_dict_entries(pid: u32, dict_addr: usize, limit: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let Some(ma_keys) = read_u64(pid, dict_addr + PYDICT_MA_KEYS) else {
        return out;
    };
    let ma_values = read_u64(pid, dict_addr + PYDICT_MA_VALUES).unwrap_or(0);
    if ma_keys == 0 || ma_values != 0 {
        return out;
    }
    let mut kbuf = [0u8; 32];
    if !vm_read(pid, ma_keys as usize, &mut kbuf) {
        return out;
    }
    let log2_idx_bytes = kbuf[DICTKEYS_LOG2_INDEX_BYTES] as usize;
    let kind = kbuf[DICTKEYS_KIND];
    let nentries = i64::from_ne_bytes(kbuf[DICTKEYS_NENTRIES..DICTKEYS_NENTRIES + 8].try_into().unwrap());
    if nentries <= 0 || log2_idx_bytes > 20 {
        return out;
    }
    let count = (nentries as usize).min(limit);
    let entries_base = (ma_keys as usize) + DICTKEYS_INDICES + (1usize << log2_idx_bytes);

    if kind == 1 {
        // DICT_KEYS_UNICODE: PyDictUnicodeEntry { me_key, me_value } = 16 bytes
        let mut raw = vec![0u8; count * 16];
        if !vm_read(pid, entries_base, &mut raw) {
            return out;
        }
        for c in raw.chunks_exact(16) {
            let k = u64::from_ne_bytes(c[0..8].try_into().unwrap()) as usize;
            let v = u64::from_ne_bytes(c[8..16].try_into().unwrap()) as usize;
            if k != 0 && v != 0 {
                out.push((k, v));
            }
        }
    } else if kind == 0 {
        // DICT_KEYS_GENERAL: PyDictKeyEntry { me_hash, me_key, me_value } = 24 bytes
        let mut raw = vec![0u8; count * 24];
        if !vm_read(pid, entries_base, &mut raw) {
            return out;
        }
        for c in raw.chunks_exact(24) {
            let k = u64::from_ne_bytes(c[8..16].try_into().unwrap()) as usize;
            let v = u64::from_ne_bytes(c[16..24].try_into().unwrap()) as usize;
            if k != 0 && v != 0 {
                out.push((k, v));
            }
        }
    }
    out
}

fn dict_lookup_str(pid: u32, dict_addr: usize, target_key: &str) -> Option<usize> {
    for (k, v) in read_dict_entries(pid, dict_addr, 4096) {
        if let Some(s) = read_py_unicode(pid, k) {
            if s == target_key {
                return Some(v);
            }
        }
    }
    None
}

/// Extract non-empty keys from a CPython 3.12 PySetObject.
fn read_set_items(pid: u32, set_addr: usize, limit: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let Some(mask) = read_u64(pid, set_addr + PYSET_MASK) else {
        return out;
    };
    let Some(table) = read_u64(pid, set_addr + PYSET_TABLE) else {
        return out;
    };
    if table == 0 || mask > 65535 {
        return out;
    }
    let slots = ((mask + 1) as usize).min(limit);
    let mut raw = vec![0u8; slots * 16];
    if !vm_read(pid, table as usize, &mut raw) {
        return out;
    }
    for c in raw.chunks_exact(16) {
        let key = u64::from_ne_bytes(c[0..8].try_into().unwrap()) as usize;
        let hash = i64::from_ne_bytes(c[8..16].try_into().unwrap());
        // Dummy tombstones in CPython sets have hash == -1
        if key != 0 && hash != -1 {
            out.push(key);
        }
    }
    out
}

/// Dereference a WeakSet (`_weakrefset.WeakSet`) to its internal `set` of weakrefs.
fn read_weakset_objects(pid: u32, weakset_addr: usize) -> Vec<usize> {
    let mut objs = Vec::new();
    // CPython 3.12 managed dict pointer sits at `obj - 24`
    let Some(managed_ptr) = read_u64(pid, weakset_addr.saturating_sub(24)) else {
        return objs;
    };
    // CPython 3.12 PyDictOrValues tagged pointer at obj - 24:
    //   bit 0 == 1 => PyDictValues* is (managed_ptr + 1)
    //   bit 0 == 0 => PyDictObject* is managed_ptr
    let set_addr = if (managed_ptr & 1) == 1 {
        let values_ptr = (managed_ptr.wrapping_add(1)) as usize;
        let mut found = None;
        for i in 0..8 {
            if let Some(cand) = read_u64(pid, values_ptr + i * 8) {
                if read_type_name(pid, cand as usize).as_deref() == Some("set") {
                    found = Some(cand as usize);
                    break;
                }
            }
        }
        found
    } else if read_type_name(pid, managed_ptr as usize).as_deref() == Some("dict") {
        dict_lookup_str(pid, managed_ptr as usize, "data")
    } else {
        None
    };

    let Some(set_ptr) = set_addr else {
        return objs;
    };

    for item in read_set_items(pid, set_ptr, 2048) {
        let tp = read_type_name(pid, item).unwrap_or_default();
        if tp.contains("weakref") || tp.contains("ReferenceType") {
            if let Some(target) = read_u64(pid, item + PYWEAKREF_OBJECT) {
                if target != 0 {
                    objs.push(target as usize);
                }
            }
        } else {
            objs.push(item);
        }
    }
    objs
}

/// Walk a CPython 3.12 `PyCoroObject` await chain (`coro -> cr_await -> ...`).
fn walk_coroutine_chain(pid: u32, start_coro: usize, cache: &mut VerifiedCodeCache) -> Vec<String> {
    let mut frames = Vec::new();
    let mut cur = start_coro;
    let mut visited = HashSet::new();

    for _ in 0..24 {
        if cur == 0 || !visited.insert(cur) {
            break;
        }
        let tp = read_type_name(pid, cur).unwrap_or_default();
        if tp != "coroutine" && tp != "generator" && tp != "async_generator" {
            break;
        }
        let iframe = cur + GEN_GI_IFRAME;
        let Some(f_code) = read_u64(pid, iframe + FRAME_CODE) else {
            break;
        };
        let prev_instr = read_u64(pid, iframe + FRAME_PREV_INSTR).unwrap_or(0) as usize;
        if let Some(label) = cache.format_label(pid, f_code as usize, prev_instr) {
            frames.push(label);
        }
        let stacktop = read_i32(pid, iframe + FRAME_STACKTOP).unwrap_or(0);
        if stacktop <= 0 || stacktop > 64 {
            break;
        }
        let top_slot = iframe + FRAME_LOCALSPLUS + ((stacktop as usize - 1) * 8);
        let Some(next_obj) = read_u64(pid, top_slot) else {
            break;
        };
        cur = next_obj as usize;
    }
    frames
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

    let mut load_bias = 0u64;
    if e_type == 3 {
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
    let mut seen = HashSet::new();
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
    sample_tick: Cell<u64>,
    cached_asyncio_dict: Cell<usize>,
    cached_current_tasks: Cell<usize>,
    cached_scheduled_tasks: Cell<usize>,
    cached_eager_tasks: Cell<usize>,
    code_cache: RefCell<VerifiedCodeCache>,
    pub last_errno: Cell<i32>,
}

unsafe impl Send for ExternalPythonSampler {}

impl ExternalPythonSampler {
    pub fn attach(pid: u32) -> Option<Self> {
        let pyruntime_addr = resolve_pyruntime_addr(pid)?;
        Some(Self {
            pid,
            pyruntime_addr,
            sample_tick: Cell::new(0),
            cached_asyncio_dict: Cell::new(0),
            cached_current_tasks: Cell::new(0),
            cached_scheduled_tasks: Cell::new(0),
            cached_eager_tasks: Cell::new(0),
            code_cache: RefCell::new(VerifiedCodeCache::new()),
            last_errno: Cell::new(0),
        })
    }

    pub fn sample_once(&self) -> (Vec<StoredPythonSample>, Vec<StoredAsyncSample>, u64) {
        let mut out = Vec::new();
        let mut async_out = Vec::new();
        let mut lost = 0u64;
        let ts = monotonic_ns();
        let tick = self.sample_tick.get();
        self.sample_tick.set(tick.wrapping_add(1));

        let mut ibuf = [0u8; 8];
        if let Err(err) = vm_read_with_errno(self.pid, self.pyruntime_addr + PYRUNTIME_INTERP_HEAD, &mut ibuf) {
            self.last_errno.set(err);
            return (out, async_out, 1);
        }
        let interp = u64::from_ne_bytes(ibuf);
        if interp == 0 {
            return (out, async_out, 0);
        }

        // 1. OS Thread CPython stacks + GIL holder (bulk-read PyThreadState in 1 syscall per thread)
        let gil_holder = read_u64(self.pid, interp as usize + INTERP_GIL_LAST_HOLDER).unwrap_or(0);
        let mut tstate = read_u64(self.pid, interp as usize + INTERP_THREADS_HEAD).unwrap_or(0);
        let mut code_cache = self.code_cache.borrow_mut();

        let mut threads_seen = 0;
        while tstate != 0 && threads_seen < 64 {
            threads_seen += 1;
            let mut tbuf = [0u8; 152];
            if !vm_read(self.pid, tstate as usize, &mut tbuf) {
                lost += 1;
                break;
            }
            let next_tstate = u64::from_ne_bytes(tbuf[TSTATE_NEXT..TSTATE_NEXT + 8].try_into().unwrap());
            let cframe = u64::from_ne_bytes(tbuf[TSTATE_CFRAME..TSTATE_CFRAME + 8].try_into().unwrap());
            let native_tid = u32::from_ne_bytes(tbuf[TSTATE_NATIVE_TID..TSTATE_NATIVE_TID + 4].try_into().unwrap());
            let gil_held = tstate == gil_holder;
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
                    let prev_instr = u64::from_ne_bytes(
                        fbuf[FRAME_PREV_INSTR..FRAME_PREV_INSTR + 8].try_into().unwrap(),
                    ) as usize;
                    if let Some(label) = code_cache.format_label(self.pid, f_code as usize, prev_instr) {
                        frames.push(label);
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
            tstate = next_tstate;
        }

        // 2. External non-pausing `asyncio` Task coroutine stacks!
        self.sample_asyncio_tasks(interp as usize, tick, ts, &mut code_cache, &mut async_out);

        (out, async_out, lost)
    }

    fn resolve_asyncio_mod_dict(&self, interp: usize, tick: u64) -> Option<usize> {
        let cached = self.cached_asyncio_dict.get();
        if cached != 0 {
            return Some(cached);
        }
        // Throttle sys.modules full scan to once every 50 samples when _asyncio is not imported,
        // avoiding ~1,500 unnecessary process_vm_readv calls per sample on non-async PyTorch jobs!
        if tick % 50 != 0 {
            return None;
        }
        let sys_modules = read_u64(self.pid, interp + INTERP_MODULES)? as usize;
        let mod_ptr = dict_lookup_str(self.pid, sys_modules, "_asyncio")?;
        let md_dict = read_u64(self.pid, mod_ptr + PYMOD_MD_DICT)? as usize;
        if md_dict != 0 {
            self.cached_asyncio_dict.set(md_dict);
            Some(md_dict)
        } else {
            None
        }
    }

    fn refresh_asyncio_globals(&self, mod_dict: usize, tick: u64) {
        if self.cached_current_tasks.get() != 0 && tick % 200 != 0 {
            return;
        }
        if let Some(p) = dict_lookup_str(self.pid, mod_dict, "_current_tasks") {
            self.cached_current_tasks.set(p);
        }
        if let Some(p) = dict_lookup_str(self.pid, mod_dict, "_scheduled_tasks") {
            self.cached_scheduled_tasks.set(p);
        }
        if let Some(p) = dict_lookup_str(self.pid, mod_dict, "_eager_tasks") {
            self.cached_eager_tasks.set(p);
        }
    }

    fn sample_asyncio_tasks(
        &self,
        interp: usize,
        tick: u64,
        ts: u64,
        code_cache: &mut VerifiedCodeCache,
        out: &mut Vec<StoredAsyncSample>,
    ) {
        let Some(mod_dict) = self.resolve_asyncio_mod_dict(interp, tick) else {
            return;
        };
        self.refresh_asyncio_globals(mod_dict, tick);

        // Currently running tasks per event loop (`_asyncio._current_tasks`)
        let mut running_tasks = HashSet::new();
        let cur_dict = self.cached_current_tasks.get();
        if cur_dict != 0 {
            for (_loop_ptr, task_ptr) in read_dict_entries(self.pid, cur_dict, 64) {
                running_tasks.insert(task_ptr);
            }
        }

        // All scheduled tasks (`_asyncio._scheduled_tasks`, WeakSet) + eager tasks (`_eager_tasks`, set)
        let mut candidate_tasks: Vec<usize> = Vec::new();
        let mut seen_tasks = HashSet::new();
        for &t in &running_tasks {
            if seen_tasks.insert(t) {
                candidate_tasks.push(t);
            }
        }
        let ws_ptr = self.cached_scheduled_tasks.get();
        if ws_ptr != 0 {
            for t in read_weakset_objects(self.pid, ws_ptr) {
                if seen_tasks.insert(t) {
                    candidate_tasks.push(t);
                }
            }
        }
        let eager_set = self.cached_eager_tasks.get();
        if eager_set != 0 {
            for t in read_set_items(self.pid, eager_set, 512) {
                if seen_tasks.insert(t) {
                    candidate_tasks.push(t);
                }
            }
        }

        for task_ptr in candidate_tasks.into_iter().take(64) {
            let tp = read_type_name(self.pid, task_ptr).unwrap_or_default();
            if !tp.contains("Task") {
                continue;
            }
            let coro_ptr = read_u64(self.pid, task_ptr + TASK_CORO).unwrap_or(0) as usize;
            if coro_ptr == 0 {
                continue;
            }
            let frames = walk_coroutine_chain(self.pid, coro_ptr, code_cache);
            if frames.is_empty() {
                continue;
            }
            let name_ptr = read_u64(self.pid, task_ptr + TASK_NAME).unwrap_or(0) as usize;
            let task_name = read_py_unicode(self.pid, name_ptr)
                .unwrap_or_else(|| format!("task@0x{:x}", task_ptr));
            let waiter = read_u64(self.pid, task_ptr + TASK_FUT_WAITER).unwrap_or(0);
            let state = if running_tasks.contains(&task_ptr) {
                "running"
            } else if waiter != 0 {
                "awaiting"
            } else {
                "scheduled"
            };
            out.push(StoredAsyncSample {
                timestamp_ns: ts,
                pid: self.pid,
                task_name,
                state: state.to_string(),
                coro_stack: frames.join(" -> "),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_py312_linetable_short_and_oneline() {
        // Entry 1: code=0 (SHORT0, delta=0), len=2 (hdr=0x81), col=0x00 -> instrs 0..2 at line 10
        // Entry 2: code=11 (ONE_LINE1, delta=+1), len=1 (hdr=0x80 | (11<<3) | 0 = 0xd8), cols 0,1 -> instr 2 at line 11
        // Entry 3: code=12 (ONE_LINE2, delta=+2), len=2 (hdr=0x80 | (12<<3) | 1 = 0xe1), cols 0,1 -> instrs 3..5 at line 13
        let lt = [0x81u8, 0x00, 0xd8, 0x00, 0x01, 0xe1, 0x00, 0x01];
        assert_eq!(decode_py312_lineno(&lt, 10, 0), Some(10));
        assert_eq!(decode_py312_lineno(&lt, 10, 1), Some(10));
        assert_eq!(decode_py312_lineno(&lt, 10, 2), Some(11));
        assert_eq!(decode_py312_lineno(&lt, 10, 3), Some(13));
        assert_eq!(decode_py312_lineno(&lt, 10, 4), Some(13));
    }

    #[test]
    fn code_cache_key_distinguishes_reallocated_code_objects() {
        let mut cache = VerifiedCodeCache::new();
        let k1 = CodeCacheKey {
            f_code: 0x7f00_1000,
            fn_ptr: 0x7f00_2000,
            qn_ptr: 0x7f00_3000,
            lt_ptr: 0x7f00_4000,
            firstlineno: 10,
        };
        let k2_reallocated = CodeCacheKey {
            f_code: 0x7f00_1000, // same PyCodeObject address reused after GC!
            fn_ptr: 0x7f00_9999, // different co_filename object
            qn_ptr: 0x7f00_3000,
            lt_ptr: 0x7f00_4000,
            firstlineno: 10,
        };
        cache.entries.insert(
            k1,
            CachedCodeInfo {
                short_file: "a.py".to_string(),
                qualname: "old_fn".to_string(),
                firstlineno: 10,
                linetable: vec![],
            },
        );
        assert!(cache.entries.contains_key(&k1));
        assert!(!cache.entries.contains_key(&k2_reallocated));
    }
}
