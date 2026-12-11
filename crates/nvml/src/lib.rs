//! The GPU's state from NVML: memory, load, power, temperature and clocks of device 0. NVML reads driver counters and
//! never creates a CUDA context, so a process using it stays small.

use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr};

#[repr(C)]
#[derive(Default)]
struct Memory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

extern "C" {
    fn nvmlInit_v2() -> c_int;
    fn nvmlDeviceGetHandleByIndex_v2(index: c_uint, device: *mut *mut c_void) -> c_int;
    fn nvmlDeviceGetName(device: *mut c_void, name: *mut c_char, length: c_uint) -> c_int;
    fn nvmlDeviceGetMemoryInfo(device: *mut c_void, memory: *mut Memory) -> c_int;
    fn nvmlDeviceGetUtilizationRates(device: *mut c_void, util: *mut Utilization) -> c_int;
    fn nvmlDeviceGetPowerUsage(device: *mut c_void, milliwatts: *mut c_uint) -> c_int;
    fn nvmlDeviceGetTemperature(device: *mut c_void, sensor: c_int, celsius: *mut c_uint) -> c_int;
    fn nvmlDeviceGetClockInfo(device: *mut c_void, clock: c_int, mhz: *mut c_uint) -> c_int;
}

/// One reading of the GPU.
#[derive(Debug, Default)]
pub struct Reading {
    pub name: String,
    pub mem_used_mib: u64,
    pub mem_total_mib: u64,
    pub load_pct: u32,
    pub mem_load_pct: u32,
    pub power_w: f64,
    pub temp_c: u32,
    pub sm_mhz: u32,
    pub mem_mhz: u32,
}

/// Device 0 of an initialized NVML.
pub struct Gpu(*mut c_void);

// SAFETY: NVML handles are thread-safe (NVML's documentation: all calls are thread-safe).
unsafe impl Send for Gpu {}
// SAFETY: as above.
unsafe impl Sync for Gpu {}

fn ok(code: c_int, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("NVML {what}: error {code}"))
    }
}

impl Gpu {
    pub fn open() -> Result<Gpu, String> {
        let mut d: *mut c_void = std::ptr::null_mut();
        // SAFETY: plain init; d is a valid out pointer.
        unsafe {
            ok(nvmlInit_v2(), "init")?;
            ok(nvmlDeviceGetHandleByIndex_v2(0, &mut d), "device 0")?;
        }
        Ok(Gpu(d))
    }

    pub fn read(&self) -> Result<Reading, String> {
        let (mut m, mut u) = (Memory::default(), Utilization::default());
        let (mut mw, mut t, mut sm, mut mc) = (0, 0, 0, 0);
        let mut name = [0 as c_char; 96];
        // SAFETY: the handle came from nvmlDeviceGetHandleByIndex_v2; every out pointer is a live local.
        unsafe {
            ok(
                nvmlDeviceGetName(self.0, name.as_mut_ptr(), name.len() as c_uint),
                "name",
            )?;
            ok(nvmlDeviceGetMemoryInfo(self.0, &mut m), "memory")?;
            ok(nvmlDeviceGetUtilizationRates(self.0, &mut u), "load")?;
            ok(nvmlDeviceGetPowerUsage(self.0, &mut mw), "power")?;
            ok(nvmlDeviceGetTemperature(self.0, 0, &mut t), "temperature")?; // 0: the GPU die
            ok(nvmlDeviceGetClockInfo(self.0, 1, &mut sm), "SM clock")?; // 1: SM
            ok(nvmlDeviceGetClockInfo(self.0, 2, &mut mc), "memory clock")?; // 2: memory
        }
        // SAFETY: NVML wrote a NUL-terminated name into the buffer.
        let name = unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned();
        Ok(Reading {
            name,
            mem_used_mib: m.used >> 20,
            mem_total_mib: m.total >> 20,
            load_pct: u.gpu,
            mem_load_pct: u.memory,
            power_w: mw as f64 / 1000.0,
            temp_c: t,
            sm_mhz: sm,
            mem_mhz: mc,
        })
    }
}
