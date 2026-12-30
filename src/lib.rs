#![deny(unsafe_code)]
//! Linux `/dev/*` capability engine & remote accelerator leasing (`devlease`):
//! - Device capability `0+1`, synthetic `/sys` & `udev`, and rename-safe `/dev/*` stubs
//! - 2D/SW `virtio-gpu` (microVM) vs `SW`/`VKMS` DTLS/SRTP (CVM) & `waypipe`
//! - 2-phase `arbiter_epoch` `topology_changed` -> `topology_ack` (0 un-acked FD yanks)
//! - 4-step `resource_yield`/driver-C/R + dormant hold blocking
//! - Fail-closed pointer-`ioctl` rejection, after which the next open of the device is `node-bound`
//! - Sole GPU dispatch policy: CUDA API remoting, Metal compute RPC, `node-bound` VFIO migration, or an opt-in process sandbox in a trusted `SignedArtifactOnly` pool, and never a bare host
//! - Live Linux PCI/sysfs/dev scanner, `seccomp_unotify` policy, netlink `KOBJECT_UEVENT`,
//!   and VFIO / CUDA-ROCm / `virtio-gpu` descriptor builders
//! - Pure-Rust macOS `ext.apple/metal-objc2`, `ext.apple/mlx`, and `ext.apple/ane` adapters
//!   with IOKit HID/battery/thermal owner preemption gating
//! - Live `/run/fabric/runtimes/*.sock` `AF_UNIX` transport with `cas-direct` `SCM_RIGHTS`
//!   FD handoff plus Windows DirectML descriptor contract

pub mod apple_runtime;
#[forbid(unsafe_code)]
pub mod cuda;
#[allow(unsafe_code)]
pub mod cuda_driver;
#[forbid(unsafe_code)]
pub mod cuse;
#[forbid(unsafe_code)]
pub mod gpu_policy;
#[forbid(unsafe_code)]
pub mod gpu_rpc;
#[forbid(unsafe_code)]
pub mod gpu_sandbox;
#[forbid(unsafe_code)]
pub mod linux_devices;
#[allow(unsafe_code)]
pub mod metal_compute;
#[forbid(unsafe_code)]
pub mod node_bound;
#[forbid(unsafe_code)]
pub mod placeholder;
#[cfg(unix)]
#[forbid(unsafe_code)]
pub mod pressure;
#[forbid(unsafe_code)]
pub mod runtime_sock;
#[forbid(unsafe_code)]
pub mod sysfs_udev;
#[forbid(unsafe_code)]
pub mod topology;
#[forbid(unsafe_code)]
pub mod usbip;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

use async_trait::async_trait;
use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_schema::lease::Digest32;
use fabric_schema::resources::DeviceMetrics;
use fabric_traits::{
    DeviceAttachment, FabricError, FabricResult, NodeBoundHandler, RemoteDeviceTransport,
};
use serde::{Deserialize, Serialize};

pub use apple_runtime::{
    probe_apple_owner_preempt, probe_metal_device, AppleAcceleratorRuntime, AppleBackendKind,
    AppleMetalDeviceInfo, ApplePreemptGate, ApplePreemptSnapshot, AppleThermalState,
    APPLE_ANE_RUNTIME_ID, APPLE_METAL_RUNTIME_ID, APPLE_MLX_RUNTIME_ID,
};
#[cfg(target_os = "linux")]
pub use linux_devices::NetlinkUeventSocket;
pub use linux_devices::{
    build_cuda_descriptor, build_rocm_descriptor, build_vfio_descriptor,
    build_virtio_gpu_descriptor, parse_kobject_uevent, scan_dev_nodes_in, scan_linux_host_devices,
    scan_sysfs_pci_dir, AcceleratorRpcDescriptor, ComputeBackendKind, DecodedIoctl,
    HostDeviceInventory, IoctlAction, KernelUevent, PciDeviceInfo, SeccompAddFdRequest,
    SeccompIoctlPolicy, VfioDescriptor, VirtioGpuDescriptor,
};
pub use runtime_sock::{
    discover_runtime_sockets, runtime_socket_path, CasDirectFdHeader, DirectMlDescriptor,
    PluginRpcRequest, PluginRpcResponse, DEFAULT_RUNTIME_SOCK_DIR, MAX_CAS_DIRECT_FDS,
    WINDOWS_DIRECTML_LEGACY_ALIAS, WINDOWS_DIRECTML_RUNTIME_ID,
};
#[cfg(unix)]
pub use runtime_sock::{recv_cas_direct_fds, send_cas_direct_fds};

use crate::sysfs_udev::{DisplayMode, SysfsDescriptor, SysfsUdevRegistry, UdevEvent};
use crate::topology::{ArbiterEpochCoordinator, DeviceDelta, TopologyTransition, YieldPhase};

/// Configuration for registering a host accelerator/device into [`DevleaseEngine`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegisteredDeviceSpec {
    pub device_id: String,
    pub pci_bdf: String,
    pub driver: String,
    pub display_mode: DisplayMode,
    pub vram_bytes: u64,
    pub sriov_slices: u32,
    pub hw_cc_gpu: bool,
    pub checkpointable: bool,
    pub node_bound: bool,
    pub pointer_ioctls: BTreeSet<u64>,
}

impl RegisteredDeviceSpec {
    #[must_use]
    pub fn to_sysfs_descriptor(&self) -> SysfsDescriptor {
        let sanitized = self.device_id.replace('/', "-");
        SysfsDescriptor {
            device_id: self.device_id.clone(),
            sys_path: format!("/sys/bus/pci/devices/{}", self.pci_bdf),
            dev_node_path: format!("/dev/fabric-dev-{sanitized}"),
            pci_bdf: self.pci_bdf.clone(),
            driver: self.driver.clone(),
            display_mode: self.display_mode,
            metrics: DeviceMetrics {
                device_id: self.device_id.clone(),
                vram_bytes: self.vram_bytes,
                sriov_slices: self.sriov_slices,
                hw_cc_gpu: self.hw_cc_gpu,
                checkpointable: self.checkpointable,
            },
            node_bound: self.node_bound,
        }
    }
}

/// Local stateful [`NodeBoundHandler`] recording VFIO hotplug, yield events, and evacuations.
#[derive(Debug, Default)]
pub struct LocalNodeBoundHandler {
    held_sessions: Mutex<BTreeSet<[u8; 16]>>,
    vfio_attached: Mutex<BTreeMap<([u8; 16], String), bool>>,
    yield_log: Mutex<Vec<(String, String)>>,
    evacuations: Mutex<Vec<([u8; 16], HostId)>>,
}

impl LocalNodeBoundHandler {
    pub fn mark_held(&self, session_id: [u8; 16], held: bool) -> FabricResult<()> {
        let mut guard = self
            .held_sessions
            .lock()
            .map_err(|_| FabricError::Transport("held_sessions lock poisoned".into()))?;
        if held {
            guard.insert(session_id);
        } else {
            guard.remove(&session_id);
        }
        Ok(())
    }

    pub fn yield_events(&self) -> FabricResult<Vec<(String, String)>> {
        let guard = self
            .yield_log
            .lock()
            .map_err(|_| FabricError::Transport("yield_log lock poisoned".into()))?;
        Ok(guard.clone())
    }

    pub fn evacuations(&self) -> FabricResult<Vec<([u8; 16], HostId)>> {
        let guard = self
            .evacuations
            .lock()
            .map_err(|_| FabricError::Transport("evacuations lock poisoned".into()))?;
        Ok(guard.clone())
    }

    pub fn vfio_state(&self, session_id: [u8; 16], pci_bdf: &str) -> FabricResult<Option<bool>> {
        let guard = self
            .vfio_attached
            .lock()
            .map_err(|_| FabricError::Transport("vfio_attached lock poisoned".into()))?;
        Ok(guard.get(&(session_id, pci_bdf.to_string())).copied())
    }
}

#[async_trait]
impl NodeBoundHandler for LocalNodeBoundHandler {
    async fn evacuate_to_host(
        &self,
        session_id: [u8; 16],
        target_host: HostId,
    ) -> FabricResult<()> {
        {
            let mut evac = self
                .evacuations
                .lock()
                .map_err(|_| FabricError::Transport("evacuations lock poisoned".into()))?;
            evac.push((session_id, target_host));
        }
        self.mark_held(session_id, false)?;
        Ok(())
    }

    async fn vfio_hotplug(
        &self,
        session_id: [u8; 16],
        pci_bdf: &str,
        attach: bool,
    ) -> FabricResult<()> {
        let has_another = {
            let mut guard = self
                .vfio_attached
                .lock()
                .map_err(|_| FabricError::Transport("vfio_attached lock poisoned".into()))?;
            guard.insert((session_id, pci_bdf.to_string()), attach);
            guard
                .iter()
                .any(|((session, _), attached)| *session == session_id && *attached)
        };
        if attach || !has_another {
            self.mark_held(session_id, attach)?;
        }
        Ok(())
    }

    async fn emit_resource_yield(&self, device_id: &str, target_state: &str) -> FabricResult<()> {
        let mut guard = self
            .yield_log
            .lock()
            .map_err(|_| FabricError::Transport("yield_log lock poisoned".into()))?;
        guard.push((device_id.to_string(), target_state.to_string()));
        Ok(())
    }

    async fn block_dormant_if_held(&self, session_id: [u8; 16]) -> FabricResult<bool> {
        let guard = self
            .held_sessions
            .lock()
            .map_err(|_| FabricError::Transport("held_sessions lock poisoned".into()))?;
        Ok(guard.contains(&session_id))
    }
}

/// Core `/dev/*` capability leasing and remote accelerator engine implementing [`RemoteDeviceTransport`].
#[derive(Debug)]
pub struct DevleaseEngine<H: NodeBoundHandler> {
    handler: H,
    sysfs: Mutex<SysfsUdevRegistry>,
    arbiter: Mutex<ArbiterEpochCoordinator>,
    pointer_ioctls: Mutex<BTreeMap<String, BTreeSet<u64>>>,
    attachments: Mutex<BTreeMap<([u8; 16], String), DeviceAttachment>>,
}

impl<H: NodeBoundHandler> DevleaseEngine<H> {
    pub fn new(handler: H) -> Self {
        Self {
            handler,
            sysfs: Mutex::new(SysfsUdevRegistry::default()),
            arbiter: Mutex::new(ArbiterEpochCoordinator::new(1)),
            pointer_ioctls: Mutex::new(BTreeMap::new()),
            attachments: Mutex::new(BTreeMap::new()),
        }
    }

    pub const fn handler(&self) -> &H {
        &self.handler
    }

    pub fn register_device(&self, spec: RegisteredDeviceSpec) -> FabricResult<SysfsDescriptor> {
        let desc = spec.to_sysfs_descriptor();
        let topo_seq = {
            let arbiter = self
                .arbiter
                .lock()
                .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
            arbiter.topology_seq()
        };
        {
            let mut sys = self
                .sysfs
                .lock()
                .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
            sys.register(desc.clone(), topo_seq);
        }
        {
            let mut ioctls = self
                .pointer_ioctls
                .lock()
                .map_err(|_| FabricError::Transport("pointer_ioctls lock poisoned".into()))?;
            ioctls.insert(spec.device_id, spec.pointer_ioctls);
        }
        Ok(desc)
    }

    /// Announce to one rank that it will lose `device_id`, and return the `(arbiter_epoch, topology_seq)` it has to acknowledge.
    pub fn begin_topology_change(
        &self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
        grace_ttl_ms: u64,
    ) -> FabricResult<(u64, u64)> {
        let tr = self.begin_gang_topology_change(
            BTreeSet::from([session_id]),
            device_id,
            DeviceDelta::Removed,
            now_boot,
            grace_ttl_ms,
        )?;
        Ok((tr.arbiter_epoch, tr.topology_seq))
    }

    /// Announce a change of `device_id` to every rank of a gang. None of them loses the device before all have acknowledged or the grace period has ended.
    pub fn begin_gang_topology_change(
        &self,
        ranks: BTreeSet<[u8; 16]>,
        device_id: &str,
        delta: DeviceDelta,
        now_boot: BootTime,
        grace_ttl_ms: u64,
    ) -> FabricResult<TopologyTransition> {
        let tr = {
            let mut arbiter = self
                .arbiter
                .lock()
                .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
            arbiter.begin_transition(ranks, device_id, delta, now_boot, grace_ttl_ms)
        };
        self.push_topology_changed(&tr)?;
        Ok(tr)
    }

    /// Take over as arbiter under `next_epoch`; see [`ArbiterEpochCoordinator::advance_epoch`].
    pub fn advance_arbiter_epoch(
        &self,
        next_epoch: u64,
        highest_rank_seq: u64,
        now_boot: BootTime,
    ) -> FabricResult<Vec<TopologyTransition>> {
        let reissued = self
            .arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .advance_epoch(next_epoch, highest_rank_seq, now_boot)?;
        for tr in &reissued {
            self.push_topology_changed(tr)?;
        }
        self.forget_stale_stubs()?;
        Ok(reissued)
    }

    /// Forget the stubs of earlier arbiters whose device no session has any more. Nobody can attach a session with one of those.
    fn forget_stale_stubs(&self) -> FabricResult<()> {
        let current_epoch = self
            .arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .current_epoch();
        let attached: BTreeSet<(String, u64)> = self
            .attachments
            .lock()
            .map_err(|_| FabricError::Transport("attachments lock poisoned".into()))?
            .values()
            .map(|attachment| (attachment.device_id.clone(), attachment.arbiter_epoch))
            .collect();
        self.sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?
            .retain_stubs(|stub| {
                stub.arbiter_epoch >= current_epoch
                    || attached.contains(&(stub.device_id.clone(), stub.arbiter_epoch))
            });
        Ok(())
    }

    /// Record that the session has the device. A later arbiter that took over since the device was opened may have dropped its stub, which is then opened again.
    fn record_attachment(
        &self,
        session_id: [u8; 16],
        attachment: DeviceAttachment,
    ) -> FabricResult<()> {
        let (device_id, arbiter_epoch) = (attachment.device_id.clone(), attachment.arbiter_epoch);
        self.attachments
            .lock()
            .map_err(|_| FabricError::Transport("attachments lock poisoned".into()))?
            .insert((session_id, device_id.clone()), attachment);
        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        if !sys.has_stub(&device_id, arbiter_epoch) {
            sys.open_stub(&device_id, arbiter_epoch)?;
        }
        Ok(())
    }

    fn push_topology_changed(&self, tr: &TopologyTransition) -> FabricResult<()> {
        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        for session_id in &tr.ranks {
            sys.push_event(UdevEvent::TopologyChanged {
                session_id: *session_id,
                arbiter_epoch: tr.arbiter_epoch,
                topology_seq: tr.topology_seq,
                grace_ttl_ms: tr.grace_ttl_ms,
            });
        }
        Ok(())
    }

    /// Record a rank's acknowledgement of `(arbiter_epoch, seq)`; see [`ArbiterEpochCoordinator::ack_topology`].
    pub fn ack_topology(
        &self,
        session_id: [u8; 16],
        device_id: &str,
        arbiter_epoch: u64,
        seq: u64,
    ) -> FabricResult<()> {
        {
            let mut arbiter = self
                .arbiter
                .lock()
                .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
            arbiter.ack_topology(session_id, device_id, arbiter_epoch, seq)?;
        }
        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        sys.push_event(UdevEvent::TopologyAck {
            session_id,
            arbiter_epoch,
            topology_seq: seq,
        });
        Ok(())
    }

    /// Change announced as `topology_seq`, while it is in progress.
    pub fn topology_transition(
        &self,
        topology_seq: u64,
    ) -> FabricResult<Option<TopologyTransition>> {
        let arbiter = self
            .arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
        Ok(arbiter.transition(topology_seq).cloned())
    }

    /// Whether every removal of `device_id` in progress has been acknowledged by all its ranks or is past its grace period.
    pub fn may_tear_down(&self, device_id: &str, now_boot: BootTime) -> FabricResult<bool> {
        let arbiter = self
            .arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
        Ok(arbiter.may_tear_down(device_id, now_boot))
    }

    /// Descriptor of a registered device.
    ///
    /// # Errors
    ///
    /// [`FabricError::NotFound`] for a device that was not registered.
    pub fn device(&self, device_id: &str) -> FabricResult<SysfsDescriptor> {
        let sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        sys.descriptor(device_id).cloned()
    }

    /// Stop waiting for ranks that did not acknowledge an addition; see [`ArbiterEpochCoordinator::finish_addition`].
    pub fn finish_addition(
        &self,
        topology_seq: u64,
        now_boot: BootTime,
    ) -> FabricResult<BTreeSet<[u8; 16]>> {
        self.arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .finish_addition(topology_seq, now_boot)
    }

    /// Whether the host can checkpoint the state that `ranks` have on the device. The state of a passed-through device belongs to the guest, out of the host's sight.
    ///
    /// # Errors
    ///
    /// [`FabricError::NotFound`] for a device that was not registered.
    pub fn can_checkpoint(
        &self,
        ranks: &BTreeSet<[u8; 16]>,
        device_id: &str,
    ) -> FabricResult<bool> {
        if !self.device(device_id)?.metrics.checkpointable {
            return Ok(false);
        }
        for rank in ranks {
            if self.is_passed_through(*rank, device_id)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Whether the session has the device by passthrough. Its attachment decides, because a rejected pointer `ioctl` marks the descriptor for later opens only.
    fn is_passed_through(&self, session_id: [u8; 16], device_id: &str) -> FabricResult<bool> {
        Ok(self
            .attachments
            .lock()
            .map_err(|_| FabricError::Transport("attachments lock poisoned".into()))?
            .get(&(session_id, device_id.to_string()))
            .is_some_and(|attachment| attachment.node_bound))
    }

    /// Record an attachment, after plugging in a device that the session gets by passthrough. A session that has the device by passthrough already keeps it as it is.
    async fn begin_attachment(
        &self,
        session_id: [u8; 16],
        attachment: DeviceAttachment,
    ) -> FabricResult<()> {
        let pci_bdf = self.device(&attachment.device_id)?.pci_bdf;
        if self.is_passed_through(session_id, &attachment.device_id)? {
            return Ok(());
        }
        if attachment.node_bound {
            self.handler
                .vfio_hotplug(session_id, &pci_bdf, true)
                .await?;
        }
        self.record_attachment(session_id, attachment)
    }

    /// Record a device that [`node_bound::migrate_node_bound`] has plugged into the session, so that [`Self::detach_at_boot`] unplugs it. `attachment` is an open of the device.
    ///
    /// # Errors
    ///
    /// [`FabricError::StaleFence`] when `attachment` was opened under an earlier arbiter.
    pub fn record_migrated(
        &self,
        session_id: [u8; 16],
        attachment: DeviceAttachment,
    ) -> FabricResult<()> {
        self.arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .validate_epoch(attachment.arbiter_epoch)?;
        self.record_attachment(
            session_id,
            DeviceAttachment {
                node_bound: true,
                ..attachment
            },
        )
    }

    /// Undo [`Self::begin_attachment`] or [`Self::record_migrated`], and return the attachment if there was one.
    async fn end_attachment(
        &self,
        session_id: [u8; 16],
        device_id: &str,
    ) -> FabricResult<Option<DeviceAttachment>> {
        if self.is_passed_through(session_id, device_id)? {
            let pci_bdf = self.device(device_id)?.pci_bdf;
            self.handler
                .vfio_hotplug(session_id, &pci_bdf, false)
                .await?;
        }
        Ok(self
            .attachments
            .lock()
            .map_err(|_| FabricError::Transport("attachments lock poisoned".into()))?
            .remove(&(session_id, device_id.to_string())))
    }

    /// Execute the 2-phase safe detach at an explicit `BootTime` (blocked before ack or `grace_ttl_ms`). A passed-through device is unplugged from the session.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while the removal waits for a rank, and the error of the [`NodeBoundHandler`] when the device could not be unplugged. The session then still has the device, a removal in progress stays in progress, and the call can be repeated.
    pub async fn detach_at_boot(
        &self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
    ) -> FabricResult<()> {
        self.arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .check_revocable(session_id, device_id, now_boot)?;
        // The removal ends only after the device is gone, because its end lets other sessions open the device.
        self.end_attachment(session_id, device_id).await?;
        self.forget_stale_stubs()?;
        let topo_seq = {
            let mut arbiter = self
                .arbiter
                .lock()
                .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
            arbiter.revoke_after_ack_or_grace(session_id, device_id, now_boot)?;
            arbiter.topology_seq()
        };
        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        sys.push_event(UdevEvent::Remove {
            device_id: device_id.to_string(),
            topology_seq: topo_seq,
        });
        Ok(())
    }

    /// Execute the full 4-step `resource_yield` / driver-C/R pipeline against [`NodeBoundHandler`], and return [`RemoteDeviceTransport::checkpoint_device_state`].
    ///
    /// The third step ends the session's attachment and unplugs a passed-through device. With `reattach_vfio` the fourth step restores what the third ended, and no more.
    pub async fn run_four_step_yield_cr(
        &self,
        session_id: [u8; 16],
        device_id: &str,
        reattach_vfio: bool,
    ) -> FabricResult<Digest32> {
        self.device(device_id)?;
        self.handler
            .emit_resource_yield(device_id, YieldPhase::PauseAndDrainQueues.as_label())
            .await?;
        let digest = self.checkpoint_device_state(device_id).await?;
        self.handler
            .emit_resource_yield(device_id, YieldPhase::DriverCheckpoint.as_label())
            .await?;
        let ended = self.end_attachment(session_id, device_id).await?;
        self.handler
            .emit_resource_yield(device_id, YieldPhase::DetachAndRebind.as_label())
            .await?;
        if let (true, Some(attachment)) = (reattach_vfio, ended) {
            self.begin_attachment(session_id, attachment).await?;
        }
        self.handler
            .emit_resource_yield(device_id, YieldPhase::ResumeOrReattach.as_label())
            .await?;
        Ok(digest)
    }

    pub fn rename_device_stub(
        &self,
        logical_id: [u8; 16],
        new_alias: &str,
    ) -> FabricResult<sysfs_udev::DevStubHandle> {
        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        sys.rename_stub_alias(logical_id, new_alias)
    }

    pub fn resolve_stub(&self, logical_id: [u8; 16]) -> FabricResult<sysfs_udev::DevStubHandle> {
        let sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        sys.resolve_by_id(logical_id).cloned()
    }

    /// The last [`sysfs_udev::EVENT_HISTORY`] events, oldest first.
    pub fn udev_events(&self) -> FabricResult<Vec<UdevEvent>> {
        let sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        Ok(sys.events().cloned().collect())
    }
}

#[async_trait]
impl<H: NodeBoundHandler> RemoteDeviceTransport for DevleaseEngine<H> {
    async fn enumerate(&self) -> FabricResult<Vec<DeviceMetrics>> {
        let sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        Ok(sys.all_metrics())
    }

    async fn open_stub(
        &self,
        device_id: &str,
        arbiter_epoch: u64,
    ) -> FabricResult<DeviceAttachment> {
        let topo_seq = {
            let arbiter = self
                .arbiter
                .lock()
                .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?;
            arbiter.validate_epoch(arbiter_epoch)?;
            if arbiter.is_draining(device_id) {
                return Err(FabricError::InvalidState(format!(
                    "device '{device_id}' is being removed"
                )));
            }
            arbiter.topology_seq()
        };

        let mut sys = self
            .sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
        let stub = sys.open_stub(device_id, arbiter_epoch)?;
        let desc = sys.descriptor(device_id)?.clone();
        Ok(DeviceAttachment {
            device_id: desc.device_id,
            synthetic_sys_path: desc.sys_path,
            dev_node_path: stub.stable_dev_node,
            arbiter_epoch,
            topology_seq: topo_seq,
            node_bound: desc.node_bound,
        })
    }

    async fn attach_remote(
        &self,
        session_id: [u8; 16],
        attachment: &DeviceAttachment,
    ) -> FabricResult<()> {
        self.arbiter
            .lock()
            .map_err(|_| FabricError::Transport("arbiter lock poisoned".into()))?
            .validate_epoch(attachment.arbiter_epoch)?;
        self.begin_attachment(session_id, attachment.clone()).await
    }

    /// Fail an `ioctl` that carries user pointers, and make later opens of the device `node_bound`.
    ///
    /// Sessions that have the device open keep their stubs and are given no device: passthrough takes a GPU policy decision and a move of the microVM, which an `open` can wait for and an open descriptor cannot.
    ///
    /// # Errors
    ///
    /// [`FabricError::PointerIoctlFallback`] for such an `ioctl`, and [`FabricError::NotFound`] for a device that was not registered.
    async fn reject_pointer_ioctl_to_node_bound(
        &self,
        device_id: &str,
        ioctl_nr: u64,
    ) -> FabricResult<()> {
        let is_explicit_pointer = {
            let ioctls = self
                .pointer_ioctls
                .lock()
                .map_err(|_| FabricError::Transport("pointer_ioctls lock poisoned".into()))?;
            let set = ioctls
                .get(device_id)
                .ok_or_else(|| FabricError::NotFound(format!("unknown device '{device_id}'")))?;
            set.contains(&ioctl_nr)
        };

        // Fail closed on explicit pointer-bearing ioctls OR Linux `_IOC` direction bit 30..=31 non-zero
        // with high bit `0x8000_0000` (pointer-read/write user buffer indicator).
        let is_ioc_ptr = (ioctl_nr & 0xC000_0000) != 0;
        if !(is_explicit_pointer || is_ioc_ptr) {
            return Ok(());
        }

        self.sysfs
            .lock()
            .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?
            .descriptor_mut(device_id)?
            .node_bound = true;
        Err(FabricError::PointerIoctlFallback(format!(
            "device '{device_id}' ioctl 0x{ioctl_nr:x} carries embedded user pointers; the next open of the device is node-bound"
        )))
    }

    /// Digest of the device id, PCI address and memory size, which names the device in a checkpoint. It covers no driver state: saving that is up to the daemon that holds the driver contexts.
    ///
    /// # Errors
    ///
    /// [`FabricError::HeldNodeBound`] for a device that is not checkpointable, and [`FabricError::NotFound`] for one that was not registered.
    async fn checkpoint_device_state(&self, device_id: &str) -> FabricResult<Digest32> {
        let desc = {
            let sys = self
                .sysfs
                .lock()
                .map_err(|_| FabricError::Transport("sysfs lock poisoned".into()))?;
            sys.descriptor(device_id)?.clone()
        };
        if !desc.metrics.checkpointable {
            return Err(FabricError::HeldNodeBound(format!(
                "device '{device_id}' is non-checkpointable and pinned node-bound"
            )));
        }

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fabric/devlease/driver-cr");
        hasher.update(desc.device_id.as_bytes());
        hasher.update(desc.pci_bdf.as_bytes());
        hasher.update(&desc.metrics.vram_bytes.to_le_bytes());
        Ok(Digest32(*hasher.finalize().as_bytes()))
    }

    async fn detach(&self, session_id: [u8; 16], device_id: &str) -> FabricResult<()> {
        self.detach_at_boot(session_id, device_id, BootTime::now())
            .await
    }
}
