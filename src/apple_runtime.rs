//! Pure-Rust macOS accelerator runtime adapters (`ext.apple/metal-objc2`, `ext.apple/mlx`,
//! `ext.apple/ane`) with live Metal probing via `objc2-metal` and `IOKit` HID/battery/thermal
//! owner preemption gating that pauses/yields leases when foreground preemption fires.

use std::collections::{BTreeMap, BTreeSet};
use std::net::Ipv6Addr;
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_schema::lease::Digest32;
use fabric_schema::runtime::{
    AttestationProfile, LivenessAndIdleSource, MediaType, RuntimeCapabilities, RuntimeId,
    StatePresenterKind,
};
use fabric_traits::{
    CheckpointHandle, ExecutionRuntime, FabricError, FabricResult, PreemptReason, RuntimeClaimSpec,
    RuntimeHandle, RuntimeInstanceStatus,
};
use serde::{Deserialize, Serialize};

pub const APPLE_METAL_RUNTIME_ID: &str = "ext.apple/metal-objc2";
pub const APPLE_MLX_RUNTIME_ID: &str = "ext.apple/mlx";
pub const APPLE_ANE_RUNTIME_ID: &str = "ext.apple/ane";

/// Apple Silicon accelerator runtime family exposed over `/run/fabric/runtimes/*.sock`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AppleBackendKind {
    MetalObjc2,
    Mlx,
    Ane,
}

impl AppleBackendKind {
    #[must_use]
    pub const fn runtime_id_str(self) -> &'static str {
        match self {
            Self::MetalObjc2 => APPLE_METAL_RUNTIME_ID,
            Self::Mlx => APPLE_MLX_RUNTIME_ID,
            Self::Ane => APPLE_ANE_RUNTIME_ID,
        }
    }

    #[must_use]
    pub const fn media_type_str(self) -> &'static str {
        match self {
            Self::MetalObjc2 => "application/vnd.apple.metal.library+cas",
            Self::Mlx => "application/vnd.apple.mlx.graph+cas",
            Self::Ane => "application/vnd.apple.ane.mlmodel+cas",
        }
    }
}

/// Mirror of `NSProcessInfoThermalState` (`0..=3`) across all platforms.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum AppleThermalState {
    Nominal,
    Fair,
    Serious,
    Critical,
}

/// Snapshot of macOS owner HID activity, battery status, thermal state, and Low Power Mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ApplePreemptSnapshot {
    pub is_macos: bool,
    pub hid_idle_ns: Option<u64>,
    pub thermal_state: AppleThermalState,
    pub low_power_mode: bool,
    pub on_battery: bool,
    pub battery_percent: Option<u8>,
    pub owner_hid_active: bool,
    pub power_or_thermal_pressure: bool,
}

impl ApplePreemptSnapshot {
    /// Returns the preemption trigger if owner input or battery/thermal pressure requires yielding.
    #[must_use]
    pub const fn preempt_reason(&self) -> Option<PreemptReason> {
        if self.owner_hid_active {
            Some(PreemptReason::OwnerInputActivity)
        } else if self.power_or_thermal_pressure {
            Some(PreemptReason::BatteryOrThermalBudget)
        } else {
            None
        }
    }
}

/// Live Metal device properties probed via `objc2-metal`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppleMetalDeviceInfo {
    pub name: String,
    pub registry_id: u64,
    pub unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub is_low_power: bool,
    pub is_headless: bool,
    pub is_removable: bool,
}

#[cfg(target_os = "macos")]
const HID_ACTIVE_THRESHOLD_NS: u64 = 30_000_000_000;

/// Probe the system default Metal GPU device via safe `objc2-metal` calls.
#[cfg(target_os = "macos")]
#[must_use]
pub fn probe_metal_device() -> Option<AppleMetalDeviceInfo> {
    use objc2_metal::{MTLCreateSystemDefaultDevice, MTLDevice};

    let dev = MTLCreateSystemDefaultDevice()?;
    Some(AppleMetalDeviceInfo {
        name: dev.name().to_string(),
        registry_id: dev.registryID(),
        unified_memory: dev.hasUnifiedMemory(),
        recommended_max_working_set_bytes: dev.recommendedMaxWorkingSetSize(),
        is_low_power: dev.isLowPower(),
        is_headless: dev.isHeadless(),
        is_removable: dev.isRemovable(),
    })
}

/// Non-macOS targets report no local Metal GPU device.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn probe_metal_device() -> Option<AppleMetalDeviceInfo> {
    None
}

/// Query native macOS `NSProcessInfo` thermal/power state and `IOKit` HID/battery properties.
#[cfg(target_os = "macos")]
#[must_use]
pub fn probe_apple_owner_preempt() -> ApplePreemptSnapshot {
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState};

    let info = NSProcessInfo::processInfo();
    let thermal_state = match info.thermalState() {
        NSProcessInfoThermalState::Nominal => AppleThermalState::Nominal,
        NSProcessInfoThermalState::Fair => AppleThermalState::Fair,
        NSProcessInfoThermalState::Serious => AppleThermalState::Serious,
        NSProcessInfoThermalState::Critical => AppleThermalState::Critical,
        _ => AppleThermalState::Serious,
    };
    let low_power_mode = info.isLowPowerModeEnabled();
    let hid_idle_ns = iokit_ffi::query_hid_idle_ns();
    let (on_battery, battery_percent) = iokit_ffi::query_battery_status();

    let owner_hid_active = hid_idle_ns.is_some_and(|ns| ns < HID_ACTIVE_THRESHOLD_NS);
    let power_or_thermal_pressure = matches!(
        thermal_state,
        AppleThermalState::Serious | AppleThermalState::Critical
    ) || low_power_mode
        || (on_battery && battery_percent.is_some_and(|pct| pct <= 20));

    ApplePreemptSnapshot {
        is_macos: true,
        hid_idle_ns,
        thermal_state,
        low_power_mode,
        on_battery,
        battery_percent,
        owner_hid_active,
        power_or_thermal_pressure,
    }
}

/// Non-macOS targets return a clean inactive owner-preemption snapshot.
#[cfg(not(target_os = "macos"))]
#[must_use]
pub fn probe_apple_owner_preempt() -> ApplePreemptSnapshot {
    ApplePreemptSnapshot {
        is_macos: false,
        hid_idle_ns: None,
        thermal_state: AppleThermalState::Nominal,
        low_power_mode: false,
        on_battery: false,
        battery_percent: None,
        owner_hid_active: false,
        power_or_thermal_pressure: false,
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod iokit_ffi {
    use core::ffi::{c_char, c_void};
    use std::ffi::CString;
    use std::ptr;

    type CFAllocatorRef = *const c_void;
    type CFTypeRef = *const c_void;
    type CFStringRef = *const c_void;
    type CFNumberRef = *const c_void;
    type CFBooleanRef = *const c_void;
    type CFDataRef = *const c_void;
    type CFMutableDictionaryRef = *mut c_void;
    type CFTypeID = usize;
    type CFIndex = isize;
    type IOObjectT = u32;
    type IOServiceT = u32;

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const K_CF_NUMBER_SINT64_TYPE: i32 = 4;

    #[link(name = "IOKit", kind = "framework")]
    unsafe extern "C" {
        fn IOServiceMatching(name: *const c_char) -> CFMutableDictionaryRef;
        fn IOServiceGetMatchingService(
            main_port: u32,
            matching: CFMutableDictionaryRef,
        ) -> IOServiceT;
        fn IORegistryEntryCreateCFProperty(
            entry: IOObjectT,
            key: CFStringRef,
            allocator: CFAllocatorRef,
            options: u32,
        ) -> CFTypeRef;
        fn IOObjectRelease(object: IOObjectT) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    unsafe extern "C" {
        fn CFStringCreateWithCString(
            alloc: CFAllocatorRef,
            c_str: *const c_char,
            encoding: u32,
        ) -> CFStringRef;
        fn CFGetTypeID(cf: CFTypeRef) -> CFTypeID;
        fn CFNumberGetTypeID() -> CFTypeID;
        fn CFBooleanGetTypeID() -> CFTypeID;
        fn CFDataGetTypeID() -> CFTypeID;
        fn CFNumberGetValue(number: CFNumberRef, the_type: i32, value_ptr: *mut c_void) -> bool;
        fn CFBooleanGetValue(boolean: CFBooleanRef) -> bool;
        fn CFDataGetLength(the_data: CFDataRef) -> CFIndex;
        fn CFDataGetBytePtr(the_data: CFDataRef) -> *const u8;
        fn CFRelease(cf: CFTypeRef);
    }

    struct CfOwned(CFTypeRef);

    impl Drop for CfOwned {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` came from a CoreFoundation Create/Copy call and is non-null.
                unsafe { CFRelease(self.0) };
            }
        }
    }

    struct IoServiceOwned(IOServiceT);

    impl Drop for IoServiceOwned {
        fn drop(&mut self) {
            if self.0 != 0 {
                // SAFETY: `self.0` is a live `io_service_t` handle returned by IOKit.
                unsafe {
                    let _ = IOObjectRelease(self.0);
                }
            }
        }
    }

    fn open_service(name: &str) -> Option<IoServiceOwned> {
        let cname = CString::new(name).ok()?;
        // SAFETY: `cname` is NUL-terminated; returned dict transfers into `IOServiceGetMatchingService`.
        let matching = unsafe { IOServiceMatching(cname.as_ptr()) };
        if matching.is_null() {
            return None;
        }
        // SAFETY: `0` is `kIOMainPortDefault`; `matching` is consumed by this call.
        let svc = unsafe { IOServiceGetMatchingService(0, matching) };
        if svc == 0 {
            None
        } else {
            Some(IoServiceOwned(svc))
        }
    }

    fn create_cf_key(key: &str) -> Option<CfOwned> {
        let ckey = CString::new(key).ok()?;
        // SAFETY: `ckey` is valid NUL-terminated UTF-8; returned `CFStringRef` is owned by `CfOwned`.
        let cf = unsafe {
            CFStringCreateWithCString(ptr::null(), ckey.as_ptr(), K_CF_STRING_ENCODING_UTF8)
        };
        if cf.is_null() {
            None
        } else {
            Some(CfOwned(cf))
        }
    }

    fn read_cf_i64(svc: &IoServiceOwned, key: &str) -> Option<i64> {
        let cf_key = create_cf_key(key)?;
        // SAFETY: `svc.0` and `cf_key.0` are valid handles; returned object is owned by `CfOwned`.
        let raw = unsafe { IORegistryEntryCreateCFProperty(svc.0, cf_key.0, ptr::null(), 0) };
        if raw.is_null() {
            return None;
        }
        let prop = CfOwned(raw);
        // SAFETY: `prop.0` is verified non-null CoreFoundation object.
        let tid = unsafe { CFGetTypeID(prop.0) };
        // SAFETY: Thread-safe constant CFTypeID lookup functions.
        let num_tid = unsafe { CFNumberGetTypeID() };
        // SAFETY: Thread-safe constant CFTypeID lookup functions.
        let data_tid = unsafe { CFDataGetTypeID() };
        if tid == num_tid {
            let mut out: i64 = 0;
            // SAFETY: `prop.0` is confirmed `CFNumberRef`; `out` is valid initialized storage.
            let ok = unsafe {
                CFNumberGetValue(
                    prop.0,
                    K_CF_NUMBER_SINT64_TYPE,
                    (&mut out as *mut i64).cast::<c_void>(),
                )
            };
            if ok {
                Some(out)
            } else {
                None
            }
        } else if tid == data_tid {
            // SAFETY: `prop.0` is confirmed `CFDataRef`.
            let len = unsafe { CFDataGetLength(prop.0) };
            if len == 8 {
                // SAFETY: `CFDataGetBytePtr` points to at least `len == 8` readable bytes.
                let bytes = unsafe { std::slice::from_raw_parts(CFDataGetBytePtr(prop.0), 8) };
                let mut arr = [0u8; 8];
                arr.copy_from_slice(bytes);
                Some(i64::from_ne_bytes(arr))
            } else {
                None
            }
        } else {
            None
        }
    }

    fn read_cf_bool(svc: &IoServiceOwned, key: &str) -> Option<bool> {
        let cf_key = create_cf_key(key)?;
        // SAFETY: `svc.0` and `cf_key.0` are valid handles.
        let raw = unsafe { IORegistryEntryCreateCFProperty(svc.0, cf_key.0, ptr::null(), 0) };
        if raw.is_null() {
            return None;
        }
        let prop = CfOwned(raw);
        // SAFETY: `prop.0` is verified non-null CoreFoundation object.
        if unsafe { CFGetTypeID(prop.0) == CFBooleanGetTypeID() } {
            // SAFETY: `prop.0` is confirmed `CFBooleanRef`.
            Some(unsafe { CFBooleanGetValue(prop.0) })
        } else {
            None
        }
    }

    pub(super) fn query_hid_idle_ns() -> Option<u64> {
        let svc = open_service("IOHIDSystem")?;
        let raw = read_cf_i64(&svc, "HIDIdleTime")?;
        u64::try_from(raw.max(0)).ok()
    }

    pub(super) fn query_battery_status() -> (bool, Option<u8>) {
        let Some(svc) = open_service("AppleSmartBattery") else {
            return (false, None);
        };
        let external = read_cf_bool(&svc, "ExternalConnected").unwrap_or(true);
        let pct = match (
            read_cf_i64(&svc, "CurrentCapacity"),
            read_cf_i64(&svc, "MaxCapacity"),
        ) {
            (Some(cur), Some(max)) if max > 0 => {
                let ratio = (cur.max(0).saturating_mul(100)) / max;
                u8::try_from(ratio.clamp(0, 100)).ok()
            }
            _ => None,
        };
        (!external, pct)
    }
}

#[derive(Debug, Default)]
struct PreemptGateState {
    active_reason: Option<PreemptReason>,
    paused_sessions: BTreeSet<[u8; 16]>,
}

/// Gate that pauses/yields leased Apple Silicon accelerator sessions on owner preemption.
#[derive(Debug, Default)]
pub struct ApplePreemptGate {
    state: Mutex<PreemptGateState>,
}

impl ApplePreemptGate {
    /// Evaluate a preemption snapshot and pause every supplied active session when triggered.
    pub fn evaluate_and_gate(
        &self,
        snapshot: &ApplePreemptSnapshot,
        active_sessions: impl IntoIterator<Item = [u8; 16]>,
    ) -> FabricResult<Option<PreemptReason>> {
        let reason = snapshot.preempt_reason();
        let mut guard = self
            .state
            .lock()
            .map_err(|_| FabricError::Transport("apple preempt gate lock poisoned".into()))?;
        guard.active_reason = reason;
        if reason.is_some() {
            guard.paused_sessions.extend(active_sessions);
        } else {
            guard.paused_sessions.clear();
        }
        Ok(reason)
    }

    pub fn active_reason(&self) -> FabricResult<Option<PreemptReason>> {
        let guard = self
            .state
            .lock()
            .map_err(|_| FabricError::Transport("apple preempt gate lock poisoned".into()))?;
        Ok(guard.active_reason)
    }

    pub fn paused_sessions(&self) -> FabricResult<BTreeSet<[u8; 16]>> {
        let guard = self
            .state
            .lock()
            .map_err(|_| FabricError::Transport("apple preempt gate lock poisoned".into()))?;
        Ok(guard.paused_sessions.clone())
    }

    pub fn is_paused(&self, session_id: [u8; 16]) -> FabricResult<bool> {
        let guard = self
            .state
            .lock()
            .map_err(|_| FabricError::Transport("apple preempt gate lock poisoned".into()))?;
        Ok(guard.paused_sessions.contains(&session_id))
    }

    pub fn ensure_admissible(&self, session_id: [u8; 16]) -> FabricResult<()> {
        let guard = self
            .state
            .lock()
            .map_err(|_| FabricError::Transport("apple preempt gate lock poisoned".into()))?;
        if let Some(reason) = guard.active_reason {
            return Err(FabricError::HeldNodeBound(format!(
                "apple accelerator paused by owner preemption: {reason:?}"
            )));
        }
        if guard.paused_sessions.contains(&session_id) {
            return Err(FabricError::HeldNodeBound(
                "apple accelerator session is paused pending owner yield release".into(),
            ));
        }
        Ok(())
    }
}

/// Pure-Rust [`ExecutionRuntime`] adapter for `ext.apple/metal-objc2`, `mlx`, and `ane`.
#[derive(Debug)]
pub struct AppleAcceleratorRuntime {
    backend: AppleBackendKind,
    host_id: HostId,
    caps: RuntimeCapabilities,
    metal_info: Option<AppleMetalDeviceInfo>,
    gate: Arc<ApplePreemptGate>,
    claims: Mutex<BTreeMap<[u8; 16], (u32, u64)>>,
}

impl AppleAcceleratorRuntime {
    pub fn new(
        backend: AppleBackendKind,
        host_id: HostId,
        metal_info: Option<AppleMetalDeviceInfo>,
        gate: Arc<ApplePreemptGate>,
        max_concurrent_claims: u32,
    ) -> FabricResult<Self> {
        let mut extra = BTreeMap::new();
        extra.insert("backend_sdk".into(), b"objc2-metal".to_vec());
        extra.insert("cas_direct_scm_rights".into(), b"true".to_vec());
        if let Some(info) = &metal_info {
            extra.insert("metal_device_name".into(), info.name.as_bytes().to_vec());
            extra.insert(
                "metal_registry_id".into(),
                info.registry_id.to_le_bytes().to_vec(),
            );
            extra.insert(
                "metal_unified_memory".into(),
                vec![u8::from(info.unified_memory)],
            );
            extra.insert(
                "metal_recommended_max_working_set_bytes".into(),
                info.recommended_max_working_set_bytes
                    .to_le_bytes()
                    .to_vec(),
            );
        }

        let caps = RuntimeCapabilities {
            runtime_id: RuntimeId::new(backend.runtime_id_str())?,
            supported_media_types: vec![MediaType(backend.media_type_str().into())],
            state_presenters: vec![StatePresenterKind::CasDirect],
            liveness_and_idle_source: LivenessAndIdleSource::RuntimeReported,
            attestation_profile: AttestationProfile::SignedWorkerQuote,
            max_concurrent_claims,
            extra,
        };

        Ok(Self {
            backend,
            host_id,
            caps,
            metal_info,
            gate,
            claims: Mutex::new(BTreeMap::new()),
        })
    }

    #[must_use]
    pub const fn backend(&self) -> AppleBackendKind {
        self.backend
    }

    #[must_use]
    pub const fn metal_info(&self) -> Option<&AppleMetalDeviceInfo> {
        self.metal_info.as_ref()
    }

    /// Evaluate a preemption snapshot and pause all currently claimed leases when triggered.
    pub fn apply_preempt_snapshot(
        &self,
        snapshot: &ApplePreemptSnapshot,
    ) -> FabricResult<Option<PreemptReason>> {
        let active: Vec<[u8; 16]> = {
            let guard = self
                .claims
                .lock()
                .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
            guard.keys().copied().collect()
        };
        self.gate.evaluate_and_gate(snapshot, active)
    }
}

#[async_trait]
impl ExecutionRuntime for AppleAcceleratorRuntime {
    fn capabilities(&self) -> &RuntimeCapabilities {
        &self.caps
    }

    async fn claim(&self, spec: RuntimeClaimSpec) -> FabricResult<RuntimeHandle> {
        self.gate.ensure_admissible(spec.session_id)?;
        let mut claims = self
            .claims
            .lock()
            .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
        if claims.len() >= self.caps.max_concurrent_claims as usize {
            return Err(FabricError::InvalidState(format!(
                "{} reached max_concurrent_claims={}",
                self.caps.runtime_id.as_str(),
                self.caps.max_concurrent_claims
            )));
        }
        claims.insert(spec.session_id, (spec.vcpus, spec.memory_bytes));
        Ok(RuntimeHandle {
            session_id: spec.session_id,
            runtime_id: self.caps.runtime_id.clone(),
            host_id: self.host_id,
            wg_vip: Ipv6Addr::new(0xfd00, 0xfa12, 0, 0, 0, 0, 0, 1),
        })
    }

    async fn resize(
        &self,
        handle: &RuntimeHandle,
        vcpus: u32,
        memory_bytes: u64,
    ) -> FabricResult<()> {
        self.gate.ensure_admissible(handle.session_id)?;
        let mut claims = self
            .claims
            .lock()
            .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
        let entry = claims
            .get_mut(&handle.session_id)
            .ok_or_else(|| FabricError::NotFound("apple accelerator claim not found".into()))?;
        *entry = (vcpus, memory_bytes);
        Ok(())
    }

    async fn instance_status(&self, handle: &RuntimeHandle) -> FabricResult<RuntimeInstanceStatus> {
        let claims = self
            .claims
            .lock()
            .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
        let (active_vcpus, memory_bytes) = claims
            .get(&handle.session_id)
            .copied()
            .ok_or_else(|| FabricError::NotFound("apple accelerator claim not found".into()))?;
        Ok(RuntimeInstanceStatus {
            session_id: handle.session_id,
            active_vcpus,
            memory_bytes,
        })
    }

    async fn checkpoint(&self, handle: &RuntimeHandle) -> FabricResult<CheckpointHandle> {
        let claims = self
            .claims
            .lock()
            .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
        let (vcpus, mem) = claims
            .get(&handle.session_id)
            .copied()
            .ok_or_else(|| FabricError::NotFound("apple accelerator claim not found".into()))?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fabric/devlease/apple-ckpt");
        hasher.update(self.caps.runtime_id.as_str().as_bytes());
        hasher.update(&handle.session_id);
        hasher.update(&vcpus.to_le_bytes());
        hasher.update(&mem.to_le_bytes());
        let digest = *hasher.finalize().as_bytes();
        let mut checkpoint_id = [0u8; 16];
        checkpoint_id.copy_from_slice(&digest[..16]);

        Ok(CheckpointHandle {
            checkpoint_id,
            cas_root: Digest32(digest),
            taken_at_boot: BootTime::now(),
        })
    }

    async fn quiesce(&self, handle: &RuntimeHandle) -> FabricResult<()> {
        let mut claims = self
            .claims
            .lock()
            .map_err(|_| FabricError::Transport("apple claims lock poisoned".into()))?;
        claims.remove(&handle.session_id);
        Ok(())
    }
}
