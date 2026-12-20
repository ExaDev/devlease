//! Live Linux host device discovery (`/sys/bus/pci/devices`, `/dev/nvidia*`,
//! `/dev/dri/renderD*`, `/dev/vfio`), `seccomp_unotify` ioctl policy & fail-closed
//! pointer-ioctl trap contract, netlink `KOBJECT_UEVENT` listener/parser, and
//! VFIO / CUDA-ROCm / `virtio-gpu` descriptor builders.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use fabric_schema::runtime::RuntimeId;
use fabric_traits::{FabricError, FabricResult};
use serde::{Deserialize, Serialize};

use crate::sysfs_udev::{DisplayMode, SysfsUdevRegistry, UdevEvent};
use crate::RegisteredDeviceSpec;

/// Standard Linux `seccomp_unotify` ioctl numbers (UAPI `<linux/seccomp.h>`).
pub const SECCOMP_IOCTL_NOTIF_RECV: u64 = 0xC050_2100;
pub const SECCOMP_IOCTL_NOTIF_SEND: u64 = 0xC018_2101;
pub const SECCOMP_IOCTL_NOTIF_ID_VALID: u64 = 0x4008_2102;
pub const SECCOMP_IOCTL_NOTIF_ADDFD: u64 = 0x4018_2103;
pub const SECCOMP_ADDFD_FLAG_SETFD: u32 = 1 << 0;
pub const SECCOMP_ADDFD_FLAG_SEND: u32 = 1 << 1;

/// Canonical out-of-tree runtime IDs for CUDA and ROCm remote-RPC descriptors.
pub const NVIDIA_CUDA_RUNTIME_ID: &str = "ext.nvidia/cuda-rpc";
pub const AMD_ROCM_RUNTIME_ID: &str = "ext.amd/rocm-rpc";

const NVIDIA_VENDOR_ID: &str = "0x10de";
const AMD_VENDOR_ID: &str = "0x1002";

/// Parsed PCI device metadata read from `/sys/bus/pci/devices/<bdf>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PciDeviceInfo {
    pub bdf: String,
    pub vendor_id: String,
    pub device_id: String,
    pub class_code: String,
    pub driver: Option<String>,
    pub iommu_group: Option<u32>,
    pub sys_path: String,
}

impl PciDeviceInfo {
    /// Returns `true` for PCI display controllers (`0x03*`) and processing accelerators (`0x12*`).
    #[must_use]
    pub fn is_display_or_accel(&self) -> bool {
        let class = self.class_code.to_ascii_lowercase();
        class.starts_with("0x03") || class.starts_with("0x12")
    }

    #[must_use]
    pub fn is_nvidia(&self) -> bool {
        self.vendor_id.eq_ignore_ascii_case(NVIDIA_VENDOR_ID)
    }

    #[must_use]
    pub fn is_amd(&self) -> bool {
        self.vendor_id.eq_ignore_ascii_case(AMD_VENDOR_ID)
    }

    /// Build a [`RegisteredDeviceSpec`] bridging this discovered PCI function into `DevleaseEngine`.
    #[must_use]
    pub fn to_registered_spec(
        &self,
        device_label: impl Into<String>,
        vram_bytes: u64,
        sriov_slices: u32,
        checkpointable: bool,
        pointer_ioctls: BTreeSet<u64>,
    ) -> RegisteredDeviceSpec {
        RegisteredDeviceSpec {
            device_id: device_label.into(),
            pci_bdf: self.bdf.clone(),
            driver: self.driver.clone().unwrap_or_else(|| "unbound".into()),
            display_mode: DisplayMode::VirtioGpu2dSw,
            vram_bytes,
            sriov_slices,
            hw_cc_gpu: false,
            checkpointable,
            node_bound: !checkpointable,
            pointer_ioctls,
        }
    }
}

/// Snapshot of host PCI devices and accelerator device nodes (`/dev/nvidia*`, `renderD*`, `vfio`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostDeviceInventory {
    pub pci_devices: Vec<PciDeviceInfo>,
    pub nvidia_nodes: Vec<String>,
    pub dri_render_nodes: Vec<String>,
    pub vfio_nodes: Vec<String>,
}

impl HostDeviceInventory {
    #[must_use]
    pub fn accelerators(&self) -> Vec<&PciDeviceInfo> {
        self.pci_devices
            .iter()
            .filter(|d| d.is_display_or_accel())
            .collect()
    }
}

fn read_trimmed(path: &Path) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn read_link_basename(path: &Path) -> Option<String> {
    fs::read_link(path)
        .ok()
        .and_then(|target| target.file_name().map(|n| n.to_string_lossy().to_string()))
}

/// Scan a sysfs PCI devices directory (real `/sys/bus/pci/devices` or a synthetic test tree).
pub fn scan_sysfs_pci_dir(pci_dir: &Path) -> FabricResult<Vec<PciDeviceInfo>> {
    if !pci_dir.exists() {
        return Ok(Vec::new());
    }
    let entries = fs::read_dir(pci_dir)
        .map_err(|e| FabricError::Transport(format!("read_dir '{}': {e}", pci_dir.display())))?;

    let mut devices = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| {
            FabricError::Transport(format!("dir entry '{}': {e}", pci_dir.display()))
        })?;
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let bdf = entry.file_name().to_string_lossy().to_string();
        let Some(vendor_id) = read_trimmed(&path.join("vendor")) else {
            continue;
        };
        let Some(device_id) = read_trimmed(&path.join("device")) else {
            continue;
        };
        let class_code = read_trimmed(&path.join("class")).unwrap_or_else(|| "0x000000".into());
        let driver = read_link_basename(&path.join("driver"));
        let iommu_group =
            read_link_basename(&path.join("iommu_group")).and_then(|name| name.parse::<u32>().ok());

        devices.push(PciDeviceInfo {
            bdf,
            vendor_id,
            device_id,
            class_code,
            driver,
            iommu_group,
            sys_path: path.to_string_lossy().to_string(),
        });
    }
    devices.sort_by(|a, b| a.bdf.cmp(&b.bdf));
    Ok(devices)
}

/// Scan `<dev_root>/nvidia*`, `<dev_root>/dri/renderD*`, and `<dev_root>/vfio/*`.
#[must_use]
pub fn scan_dev_nodes_in(dev_root: &Path) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut nvidia_nodes = Vec::new();
    if let Ok(entries) = fs::read_dir(dev_root) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            let path = entry.path();
            if name.starts_with("nvidia") && !path.is_dir() {
                nvidia_nodes.push(path.to_string_lossy().to_string());
            }
        }
    }

    let mut dri_render_nodes = Vec::new();
    if let Ok(entries) = fs::read_dir(dev_root.join("dri")) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("renderD") {
                dri_render_nodes.push(entry.path().to_string_lossy().to_string());
            }
        }
    }

    let mut vfio_nodes = Vec::new();
    if let Ok(entries) = fs::read_dir(dev_root.join("vfio")) {
        for entry in entries.flatten() {
            vfio_nodes.push(entry.path().to_string_lossy().to_string());
        }
    }

    nvidia_nodes.sort();
    dri_render_nodes.sort();
    vfio_nodes.sort();
    (nvidia_nodes, dri_render_nodes, vfio_nodes)
}

/// Probe live Linux host PCI devices and accelerator character nodes.
pub fn scan_linux_host_devices() -> FabricResult<HostDeviceInventory> {
    #[cfg(target_os = "linux")]
    {
        let pci_devices = scan_sysfs_pci_dir(Path::new("/sys/bus/pci/devices"))?;
        let (nvidia_nodes, dri_render_nodes, vfio_nodes) = scan_dev_nodes_in(Path::new("/dev"));
        Ok(HostDeviceInventory {
            pci_devices,
            nvidia_nodes,
            dri_render_nodes,
            vfio_nodes,
        })
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(HostDeviceInventory::default())
    }
}

/// Decoded Linux `_IOC(dir, type, nr, size)` fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecodedIoctl {
    pub raw: u64,
    pub direction: u8,
    pub ioc_type: u8,
    pub nr: u8,
    pub size: u16,
}

impl DecodedIoctl {
    #[must_use]
    pub const fn decode(raw: u64) -> Self {
        Self {
            raw,
            direction: ((raw >> 30) & 0x3) as u8,
            ioc_type: ((raw >> 8) & 0xff) as u8,
            nr: (raw & 0xff) as u8,
            size: ((raw >> 16) & 0x3fff) as u16,
        }
    }

    /// Non-zero `_IOC` direction bits (`_IOC_WRITE`/`_IOC_READ`) indicate a user pointer argument.
    #[must_use]
    pub const fn carries_user_pointer(self) -> bool {
        self.direction != 0
    }
}

/// Decision produced by [`SeccompIoctlPolicy::evaluate_ioctl`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum IoctlAction {
    AllowScalar,
    TrapAddFd { stable_stub_id: [u8; 16] },
    FailClosedNodeBound { reason: String },
}

/// Validated `SECCOMP_IOCTL_NOTIF_ADDFD` injection request contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SeccompAddFdRequest {
    pub notif_id: u64,
    pub src_fd: i32,
    pub new_fd: i32,
    pub new_fd_flags: u32,
    pub flags: u32,
}

impl SeccompAddFdRequest {
    pub fn validate(&self) -> FabricResult<()> {
        if self.notif_id == 0 {
            return Err(FabricError::InvalidState(
                "seccomp_unotify ADDFD requires non-zero notif_id".into(),
            ));
        }
        if self.src_fd < 0 {
            return Err(FabricError::InvalidState(
                "seccomp_unotify ADDFD requires non-negative src_fd".into(),
            ));
        }
        let known_flags = SECCOMP_ADDFD_FLAG_SETFD | SECCOMP_ADDFD_FLAG_SEND;
        if (self.flags & !known_flags) != 0 {
            return Err(FabricError::Denied(format!(
                "unknown seccomp ADDFD flags 0x{:x}",
                self.flags
            )));
        }
        if (self.flags & SECCOMP_ADDFD_FLAG_SETFD) != 0 && self.new_fd < 0 {
            return Err(FabricError::InvalidState(
                "SECCOMP_ADDFD_FLAG_SETFD requires non-negative new_fd".into(),
            ));
        }
        Ok(())
    }
}

/// `seccomp_unotify` ioctl policy filter enforcing fail-closed pointer-ioctl traps.
#[derive(Debug, Clone, Default)]
pub struct SeccompIoctlPolicy {
    allowed_scalar_ioctls: BTreeSet<u64>,
    explicit_pointer_ioctls: BTreeSet<u64>,
    addfd_stubs: BTreeMap<String, [u8; 16]>,
}

impl SeccompIoctlPolicy {
    pub fn allow_scalar(&mut self, ioctl_nr: u64) {
        self.allowed_scalar_ioctls.insert(ioctl_nr);
    }

    pub fn deny_pointer_ioctl(&mut self, ioctl_nr: u64) {
        self.explicit_pointer_ioctls.insert(ioctl_nr);
    }

    pub fn register_addfd_stub(&mut self, device_id: impl Into<String>, stable_stub_id: [u8; 16]) {
        self.addfd_stubs.insert(device_id.into(), stable_stub_id);
    }

    /// Enforce `SECCOMP_IOCTL_NOTIF_ID_VALID` TOCTOU guard before and after `/proc/tid/mem` reads.
    pub fn verify_notif_id_valid(expected_id: u64, live_id: u64) -> FabricResult<()> {
        if expected_id == 0 || expected_id != live_id {
            return Err(FabricError::InvalidState(format!(
                "seccomp_unotify TOCTOU guard failed: notif_id expected={expected_id} live={live_id}"
            )));
        }
        Ok(())
    }

    /// Classify an ioctl for a device; unknown non-scalar or explicit pointer ioctls fail closed.
    #[must_use]
    pub fn evaluate_ioctl(&self, device_id: &str, ioctl_nr: u64) -> IoctlAction {
        let decoded = DecodedIoctl::decode(ioctl_nr);
        if self.explicit_pointer_ioctls.contains(&ioctl_nr) || decoded.carries_user_pointer() {
            return IoctlAction::FailClosedNodeBound {
                reason: format!(
                    "device '{device_id}' ioctl 0x{ioctl_nr:x} (dir={}) carries user pointers; trap node-bound",
                    decoded.direction
                ),
            };
        }
        if self.allowed_scalar_ioctls.contains(&ioctl_nr) {
            return IoctlAction::AllowScalar;
        }
        if let Some(stable_stub_id) = self.addfd_stubs.get(device_id) {
            return IoctlAction::TrapAddFd {
                stable_stub_id: *stable_stub_id,
            };
        }
        IoctlAction::FailClosedNodeBound {
            reason: format!(
                "device '{device_id}' ioctl 0x{ioctl_nr:x} is not allowlisted; fail closed"
            ),
        }
    }
}

/// Parsed Linux `NETLINK_KOBJECT_UEVENT` notification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelUevent {
    pub action: String,
    pub devpath: String,
    pub subsystem: String,
    pub devname: Option<String>,
    pub seqnum: Option<u64>,
    pub driver: Option<String>,
    pub pci_slot_name: Option<String>,
    pub properties: BTreeMap<String, String>,
}

impl KernelUevent {
    /// Convert a parsed kernel uevent into a deterministic [`UdevEvent`] when applicable.
    #[must_use]
    pub fn to_udev_event(&self) -> Option<UdevEvent> {
        let device_id = self
            .pci_slot_name
            .clone()
            .or_else(|| self.devname.clone())
            .unwrap_or_else(|| self.devpath.clone());
        let seq = self.seqnum.unwrap_or(0);
        match self.action.as_str() {
            "add" => Some(UdevEvent::Add {
                device_id,
                dev_node: self
                    .devname
                    .as_deref()
                    .map(|n| {
                        if n.starts_with('/') {
                            n.to_string()
                        } else {
                            format!("/dev/{n}")
                        }
                    })
                    .unwrap_or_default(),
                sys_path: format!("/sys{}", self.devpath),
                topology_seq: seq,
            }),
            "remove" => Some(UdevEvent::Remove {
                device_id,
                topology_seq: seq,
            }),
            "move" => Some(UdevEvent::Rename {
                device_id: device_id.clone(),
                old_alias: self
                    .properties
                    .get("DEVPATH_OLD")
                    .cloned()
                    .unwrap_or_default(),
                new_alias: self.devpath.clone(),
                generation: seq,
            }),
            _ => None,
        }
    }
}

/// Parse a NUL-separated `NETLINK_KOBJECT_UEVENT` kernel payload.
pub fn parse_kobject_uevent(raw: &[u8]) -> FabricResult<KernelUevent> {
    if raw.is_empty() {
        return Err(FabricError::InvalidState("empty kobject uevent".into()));
    }
    let mut properties = BTreeMap::new();
    for segment in raw.split(|b| *b == 0) {
        if segment.is_empty() {
            continue;
        }
        let text = std::str::from_utf8(segment)
            .map_err(|e| FabricError::InvalidState(format!("invalid UTF-8 in uevent: {e}")))?;
        if let Some((k, v)) = text.split_once('=') {
            properties.insert(k.to_string(), v.to_string());
        }
    }

    let action = properties
        .get("ACTION")
        .cloned()
        .ok_or_else(|| FabricError::InvalidState("kobject uevent missing ACTION".into()))?;
    let devpath = properties
        .get("DEVPATH")
        .cloned()
        .ok_or_else(|| FabricError::InvalidState("kobject uevent missing DEVPATH".into()))?;
    let subsystem = properties
        .get("SUBSYSTEM")
        .cloned()
        .ok_or_else(|| FabricError::InvalidState("kobject uevent missing SUBSYSTEM".into()))?;

    let seqnum = properties.get("SEQNUM").and_then(|s| s.parse::<u64>().ok());

    Ok(KernelUevent {
        action,
        devpath,
        subsystem,
        devname: properties.get("DEVNAME").cloned(),
        seqnum,
        driver: properties.get("DRIVER").cloned(),
        pci_slot_name: properties.get("PCI_SLOT_NAME").cloned(),
        properties,
    })
}

/// Live Linux non-blocking `NETLINK_KOBJECT_UEVENT` multicast socket (group 1).
#[cfg(target_os = "linux")]
#[derive(Debug)]
pub struct NetlinkUeventSocket {
    fd: std::os::fd::OwnedFd,
}

#[cfg(target_os = "linux")]
impl NetlinkUeventSocket {
    /// Open and bind a non-blocking `NETLINK_KOBJECT_UEVENT` socket subscribed to kernel uevents.
    pub fn bind_kernel_uevents() -> FabricResult<Self> {
        use rustix::net::netlink::{self, SocketAddrNetlink};
        use rustix::net::{bind, socket_with, AddressFamily, SocketFlags, SocketType};

        let fd = socket_with(
            AddressFamily::NETLINK,
            SocketType::DGRAM,
            SocketFlags::CLOEXEC | SocketFlags::NONBLOCK,
            Some(netlink::KOBJECT_UEVENT),
        )
        .map_err(|e| FabricError::Transport(format!("open NETLINK_KOBJECT_UEVENT: {e}")))?;

        // Multicast group 1 delivers kernel uevent broadcasts to unprivileged listeners.
        let addr = SocketAddrNetlink::new(0, 1);
        bind(&fd, &addr)
            .map_err(|e| FabricError::Transport(format!("bind NETLINK_KOBJECT_UEVENT: {e}")))?;

        Ok(Self { fd })
    }

    /// Receive and parse one queued uevent if available, returning `Ok(None)` on `EWOULDBLOCK`.
    pub fn try_recv_event(&self) -> FabricResult<Option<KernelUevent>> {
        use rustix::io::Errno;
        use rustix::net::{recv, RecvFlags};

        let mut buf = [0u8; 8192];
        match recv(&self.fd, &mut buf, RecvFlags::empty()) {
            Ok((written, total)) => {
                if written == 0 {
                    return Ok(None);
                }
                if total > written {
                    return Err(FabricError::Transport(format!(
                        "truncated NETLINK_KOBJECT_UEVENT: written={written} total={total}"
                    )));
                }
                parse_kobject_uevent(&buf[..written]).map(Some)
            }
            Err(Errno::AGAIN) => Ok(None),
            Err(e) => Err(FabricError::Transport(format!(
                "recv NETLINK_KOBJECT_UEVENT: {e}"
            ))),
        }
    }
}

/// VFIO node-bound passthrough descriptor derived from host PCI + IOMMU group discovery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VfioDescriptor {
    pub pci_bdf: String,
    pub iommu_group: Option<u32>,
    pub vfio_group_path: Option<String>,
    pub container_path: String,
    pub node_bound: bool,
    pub reset_supported: bool,
}

/// Build a VFIO passthrough descriptor for a discovered PCI function.
pub fn build_vfio_descriptor(pci: &PciDeviceInfo, dev_root: &Path) -> FabricResult<VfioDescriptor> {
    if pci.bdf.trim().is_empty() {
        return Err(FabricError::InvalidState(
            "cannot build VFIO descriptor with empty PCI BDF".into(),
        ));
    }
    let vfio_dir = dev_root.join("vfio");
    let container_path = vfio_dir.join("vfio").to_string_lossy().to_string();
    let vfio_group_path = pci
        .iommu_group
        .map(|g| vfio_dir.join(g.to_string()).to_string_lossy().to_string());
    Ok(VfioDescriptor {
        pci_bdf: pci.bdf.clone(),
        iommu_group: pci.iommu_group,
        vfio_group_path,
        container_path,
        node_bound: true,
        reset_supported: pci.iommu_group.is_some(),
    })
}

/// Remote GPU compute RPC backend family.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBackendKind {
    Cuda,
    Rocm,
}

/// Descriptor for CUDA or ROCm remote-RPC accelerator pooling.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AcceleratorRpcDescriptor {
    pub backend: ComputeBackendKind,
    pub device_id: String,
    pub pci_bdf: String,
    pub runtime_id: RuntimeId,
    pub vram_bytes: u64,
    pub driver_version: Option<String>,
    pub dev_nodes: Vec<String>,
    pub remoteable_rpc: bool,
    pub pointer_ioctl_fallback_vfio: bool,
}

/// Build a CUDA remote-RPC descriptor (`ext.nvidia/cuda-rpc`) with fail-closed VFIO fallback.
pub fn build_cuda_descriptor(
    device_id: impl Into<String>,
    pci: &PciDeviceInfo,
    vram_bytes: u64,
    driver_version: Option<String>,
    dev_nodes: Vec<String>,
) -> FabricResult<AcceleratorRpcDescriptor> {
    Ok(AcceleratorRpcDescriptor {
        backend: ComputeBackendKind::Cuda,
        device_id: device_id.into(),
        pci_bdf: pci.bdf.clone(),
        runtime_id: RuntimeId::new(NVIDIA_CUDA_RUNTIME_ID)?,
        vram_bytes,
        driver_version,
        dev_nodes,
        remoteable_rpc: true,
        pointer_ioctl_fallback_vfio: true,
    })
}

/// Build a ROCm remote-RPC descriptor (`ext.amd/rocm-rpc`) with fail-closed VFIO fallback.
pub fn build_rocm_descriptor(
    device_id: impl Into<String>,
    pci: &PciDeviceInfo,
    vram_bytes: u64,
    driver_version: Option<String>,
    dev_nodes: Vec<String>,
) -> FabricResult<AcceleratorRpcDescriptor> {
    Ok(AcceleratorRpcDescriptor {
        backend: ComputeBackendKind::Rocm,
        device_id: device_id.into(),
        pci_bdf: pci.bdf.clone(),
        runtime_id: RuntimeId::new(AMD_ROCM_RUNTIME_ID)?,
        vram_bytes,
        driver_version,
        dev_nodes,
        remoteable_rpc: true,
        pointer_ioctl_fallback_vfio: true,
    })
}

/// Safe guest virtual display descriptor (`virtio-gpu` 2D/SW, CVM `SW`/`VKMS`, or `waypipe`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VirtioGpuDescriptor {
    pub mode: DisplayMode,
    pub driver: String,
    pub dev_node: Option<String>,
    pub virgl_3d_disabled: bool,
    pub waypipe_socket: Option<String>,
    pub dtls_srtp_required: bool,
}

/// Build a guest display descriptor keeping host 3D command-stream forwarding disabled.
#[must_use]
pub fn build_virtio_gpu_descriptor(
    is_cvm: bool,
    waypipe_socket: Option<String>,
    dev_node: Option<String>,
) -> VirtioGpuDescriptor {
    let mode = SysfsUdevRegistry::select_display_mode(is_cvm, waypipe_socket.is_some());
    VirtioGpuDescriptor {
        mode,
        driver: mode.driver_name().to_string(),
        dev_node,
        virgl_3d_disabled: mode.host_3d_command_stream_disabled(),
        waypipe_socket: if is_cvm { None } else { waypipe_socket },
        dtls_srtp_required: is_cvm,
    }
}
