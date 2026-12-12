use anyhow::{bail, Result};
use std::ffi::CString;
use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

pub const CPROF_SHM_MAGIC: u64 = 0x4350_524F_4653_484D;
pub const CPROF_SHM_VERSION: u32 = 1;

#[repr(C)]
pub struct ShmTriggerPage {
    pub magic: u64,
    pub version: u32,
    pub reserved: u32,
    pub trigger_epoch: AtomicU64,
    pub trigger_ts_ns: AtomicU64,
    pub trigger_pid: AtomicU32,
    pub trigger_kind: AtomicU32,
    pub pre_ns: u64,
    pub post_ns: u64,
    pub reason: [u8; 128],
}

pub struct ShmTriggerCoordinator {
    pub name: String,
    fd: i32,
    ptr: *mut ShmTriggerPage,
    owner: bool,
}

unsafe impl Send for ShmTriggerCoordinator {}
unsafe impl Sync for ShmTriggerCoordinator {}

impl ShmTriggerCoordinator {
    pub fn create(name: &str, pre_ns: u64, post_ns: u64) -> Result<Self> {
        let cname = CString::new(name)?;
        unsafe {
            libc::shm_unlink(cname.as_ptr());
            let fd = libc::shm_open(
                cname.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o600,
            );
            if fd < 0 {
                bail!("shm_open({}) failed: {}", name, std::io::Error::last_os_error());
            }
            if libc::ftruncate(fd, 4096) != 0 {
                libc::close(fd);
                libc::shm_unlink(cname.as_ptr());
                bail!("ftruncate({}) failed", name);
            }
            let p = libc::mmap(
                ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if p == libc::MAP_FAILED {
                libc::close(fd);
                libc::shm_unlink(cname.as_ptr());
                bail!("mmap({}) failed", name);
            }
            ptr::write_bytes(p as *mut u8, 0, 4096);
            let page = p as *mut ShmTriggerPage;
            (*page).magic = CPROF_SHM_MAGIC;
            (*page).version = CPROF_SHM_VERSION;
            (*page).pre_ns = pre_ns;
            (*page).post_ns = post_ns;
            Ok(Self {
                name: name.to_string(),
                fd,
                ptr: page,
                owner: true,
            })
        }
    }

    pub fn epoch(&self) -> u64 {
        unsafe { (*self.ptr).trigger_epoch.load(Ordering::Acquire) }
    }

    pub fn trigger_info(&self) -> (u64, u32, u32, u64) {
        unsafe {
            let epoch = (*self.ptr).trigger_epoch.load(Ordering::Acquire);
            let pid = (*self.ptr).trigger_pid.load(Ordering::Acquire);
            let kind = (*self.ptr).trigger_kind.load(Ordering::Acquire);
            let ts = (*self.ptr).trigger_ts_ns.load(Ordering::Acquire);
            (epoch, pid, kind, ts)
        }
    }

    pub fn fire(&self, pid: u32, kind: u32, ts_ns: u64, reason: &str) {
        unsafe {
            (*self.ptr).trigger_ts_ns.store(ts_ns, Ordering::Release);
            (*self.ptr).trigger_pid.store(pid, Ordering::Release);
            (*self.ptr).trigger_kind.store(kind, Ordering::Release);
            let bytes = reason.as_bytes();
            let n = bytes.len().min(127);
            ptr::copy_nonoverlapping(bytes.as_ptr(), (*self.ptr).reason.as_mut_ptr(), n);
            (*self.ptr).reason[n] = 0;
            (*self.ptr).trigger_epoch.fetch_add(1, Ordering::AcqRel);
        }
    }
}

impl Drop for ShmTriggerCoordinator {
    fn drop(&mut self) {
        unsafe {
            if !self.ptr.is_null() {
                libc::munmap(self.ptr as *mut libc::c_void, 4096);
            }
            if self.fd >= 0 {
                libc::close(self.fd);
            }
            if self.owner {
                if let Ok(cname) = CString::new(self.name.as_str()) {
                    libc::shm_unlink(cname.as_ptr());
                }
            }
        }
    }
}
