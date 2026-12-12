use cprof_protocol::GpuInfo;
use cprof_store::StoredGpuHealth;
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_uint, c_ulonglong, c_void};

type NvmlDevice = *mut c_void;
type NvmlReturn = c_uint;

#[repr(C)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvmlProcessInfo {
    pid: c_uint,
    used_gpu_memory: c_ulonglong,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

pub struct Nvml {
    _lib: *mut c_void,
    init: unsafe extern "C" fn() -> NvmlReturn,
    shutdown: unsafe extern "C" fn() -> NvmlReturn,
    device_count: unsafe extern "C" fn(*mut c_uint) -> NvmlReturn,
    device_by_index: unsafe extern "C" fn(c_uint, *mut NvmlDevice) -> NvmlReturn,
    device_name: unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
    device_uuid: unsafe extern "C" fn(NvmlDevice, *mut c_char, c_uint) -> NvmlReturn,
    device_memory: unsafe extern "C" fn(NvmlDevice, *mut NvmlMemory) -> NvmlReturn,
    device_clock: unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn,
    device_temp: unsafe extern "C" fn(NvmlDevice, c_uint, *mut c_uint) -> NvmlReturn,
    device_util: unsafe extern "C" fn(NvmlDevice, *mut NvmlUtilization) -> NvmlReturn,
    device_throttle: Option<unsafe extern "C" fn(NvmlDevice, *mut c_ulonglong) -> NvmlReturn>,
    device_compute_procs: Option<unsafe extern "C" fn(NvmlDevice, *mut c_uint, *mut NvmlProcessInfo) -> NvmlReturn>,
}

unsafe impl Send for Nvml {}
unsafe impl Sync for Nvml {}

fn load_sym<T>(lib: *mut c_void, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = unsafe { libc::dlsym(lib, c.as_ptr()) };
    if p.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&p) })
    }
}

pub fn decode_throttle(mask: u64) -> Vec<String> {
    let mut out = Vec::new();
    let table: [(u64, &str); 7] = [
        (0x0001, "gpu_idle"),
        (0x0002, "applications_clocks_setting"),
        (0x0004, "sw_power_cap"),
        (0x0008, "hw_slowdown"),
        (0x0020, "sw_thermal_slowdown"),
        (0x0040, "hw_thermal_slowdown"),
        (0x0080, "hw_power_brake_slowdown"),
    ];
    for (bit, label) in table {
        if (mask & bit) != 0 {
            out.push(label.to_string());
        }
    }
    out
}

impl Nvml {
    pub fn open() -> Option<Self> {
        let cname = CString::new("libnvidia-ml.so.1").ok()?;
        let lib = unsafe { libc::dlopen(cname.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return None;
        }
        let init: unsafe extern "C" fn() -> NvmlReturn = load_sym(lib, "nvmlInit_v2")?;
        let shutdown: unsafe extern "C" fn() -> NvmlReturn = load_sym(lib, "nvmlShutdown")?;
        let device_count = load_sym(lib, "nvmlDeviceGetCount_v2")?;
        let device_by_index = load_sym(lib, "nvmlDeviceGetHandleByIndex_v2")?;
        let device_name = load_sym(lib, "nvmlDeviceGetName")?;
        let device_uuid = load_sym(lib, "nvmlDeviceGetUUID")?;
        let device_memory = load_sym(lib, "nvmlDeviceGetMemoryInfo")?;
        let device_clock = load_sym(lib, "nvmlDeviceGetClockInfo")?;
        let device_temp = load_sym(lib, "nvmlDeviceGetTemperature")?;
        let device_util = load_sym(lib, "nvmlDeviceGetUtilizationRates")?;
        let device_throttle = load_sym(lib, "nvmlDeviceGetCurrentClocksEventReasons")
            .or_else(|| load_sym(lib, "nvmlDeviceGetCurrentClocksThrottleReasons"));
        let device_compute_procs = load_sym(lib, "nvmlDeviceGetComputeRunningProcesses_v3")
            .or_else(|| load_sym(lib, "nvmlDeviceGetComputeRunningProcesses_v2"));

        if unsafe { init() } != 0 {
            return None;
        }
        Some(Self {
            _lib: lib,
            init,
            shutdown,
            device_count,
            device_by_index,
            device_name,
            device_uuid,
            device_memory,
            device_clock,
            device_temp,
            device_util,
            device_throttle,
            device_compute_procs,
        })
    }

    pub fn list_gpus(&self) -> Vec<GpuInfo> {
        let mut count: c_uint = 0;
        if unsafe { (self.device_count)(&mut count) } != 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for idx in 0..count {
            let mut dev: NvmlDevice = std::ptr::null_mut();
            if unsafe { (self.device_by_index)(idx, &mut dev) } != 0 {
                continue;
            }
            let mut nbuf = [0 as c_char; 96];
            let mut ubuf = [0 as c_char; 96];
            let mut mem = NvmlMemory { total: 0, free: 0, used: 0 };
            let mut sm_clk: c_uint = 0;
            let mut temp: c_uint = 0;
            let mut throttle: c_ulonglong = 0;
            unsafe {
                (self.device_name)(dev, nbuf.as_mut_ptr(), nbuf.len() as c_uint);
                (self.device_uuid)(dev, ubuf.as_mut_ptr(), ubuf.len() as c_uint);
                (self.device_memory)(dev, &mut mem);
                (self.device_clock)(dev, 1, &mut sm_clk); // NVML_CLOCK_SM = 1
                (self.device_temp)(dev, 0, &mut temp); // NVML_TEMPERATURE_GPU = 0
                if let Some(f) = self.device_throttle {
                    f(dev, &mut throttle);
                }
            }
            let name = unsafe { CStr::from_ptr(nbuf.as_ptr()) }.to_string_lossy().into_owned();
            let uuid = unsafe { CStr::from_ptr(ubuf.as_ptr()) }.to_string_lossy().into_owned();
            out.push(GpuInfo {
                index: idx,
                name,
                uuid,
                memory_total_mib: mem.total / (1024 * 1024),
                memory_used_mib: mem.used / (1024 * 1024),
                sm_clock_mhz: sm_clk,
                temperature_c: temp,
                throttle_reasons: decode_throttle(throttle),
            });
        }
        out
    }

    pub fn sample_health(&self, timestamp_ns: u64) -> Vec<StoredGpuHealth> {
        let mut count: c_uint = 0;
        if unsafe { (self.device_count)(&mut count) } != 0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        for idx in 0..count {
            let mut dev: NvmlDevice = std::ptr::null_mut();
            if unsafe { (self.device_by_index)(idx, &mut dev) } != 0 {
                continue;
            }
            let mut nbuf = [0 as c_char; 96];
            let mut ubuf = [0 as c_char; 96];
            let mut sm_clk: c_uint = 0;
            let mut mem_clk: c_uint = 0;
            let mut temp: c_uint = 0;
            let mut util = NvmlUtilization { gpu: 0, memory: 0 };
            let mut throttle: c_ulonglong = 0;
            unsafe {
                (self.device_name)(dev, nbuf.as_mut_ptr(), nbuf.len() as c_uint);
                (self.device_uuid)(dev, ubuf.as_mut_ptr(), ubuf.len() as c_uint);
                (self.device_clock)(dev, 1, &mut sm_clk);
                (self.device_clock)(dev, 2, &mut mem_clk);
                (self.device_temp)(dev, 0, &mut temp);
                (self.device_util)(dev, &mut util);
                if let Some(f) = self.device_throttle {
                    f(dev, &mut throttle);
                }
            }
            let reasons = decode_throttle(throttle);
            out.push(StoredGpuHealth {
                timestamp_ns,
                device_id: idx,
                name: unsafe { CStr::from_ptr(nbuf.as_ptr()) }.to_string_lossy().into_owned(),
                uuid: unsafe { CStr::from_ptr(ubuf.as_ptr()) }.to_string_lossy().into_owned(),
                sm_clock_mhz: sm_clk,
                mem_clock_mhz: mem_clk,
                util_gpu_pct: util.gpu,
                temp_c: temp,
                throttle_reasons: if reasons.is_empty() {
                    "none".to_string()
                } else {
                    reasons.join(",")
                },
            });
        }
        out
    }

    pub fn compute_pids(&self) -> HashMap<u32, Vec<u32>> {
        let mut map: HashMap<u32, Vec<u32>> = HashMap::new();
        let Some(f) = self.device_compute_procs else {
            return map;
        };
        let mut count: c_uint = 0;
        if unsafe { (self.device_count)(&mut count) } != 0 {
            return map;
        }
        for idx in 0..count {
            let mut dev: NvmlDevice = std::ptr::null_mut();
            if unsafe { (self.device_by_index)(idx, &mut dev) } != 0 {
                continue;
            }
            let mut n: c_uint = 64;
            let mut infos = vec![
                NvmlProcessInfo {
                    pid: 0,
                    used_gpu_memory: 0,
                    gpu_instance_id: 0,
                    compute_instance_id: 0,
                };
                64
            ];
            let rc = unsafe { f(dev, &mut n, infos.as_mut_ptr()) };
            if rc == 0 {
                for info in infos.into_iter().take(n as usize) {
                    map.entry(info.pid).or_default().push(idx);
                }
            }
        }
        map
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        let _ = self.init;
        unsafe {
            (self.shutdown)();
        }
    }
}
