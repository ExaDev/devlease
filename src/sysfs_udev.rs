//! Synthetic `/sys` descriptor synthesis, `udev` `Add`/`Remove`/`Rename` event queue,
//! rename-safe `/dev/*` device stub tracking, and 2D/SW vs CVM `SW`/`VKMS` display policy.

use std::collections::{BTreeMap, VecDeque};

use fabric_schema::resources::DeviceMetrics;
use fabric_traits::{FabricError, FabricResult};
use serde::{Deserialize, Serialize};

/// Presentation policy for guest virtual display adapters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DisplayMode {
    /// Standard microVMs use 2D/SW `virtio-gpu` — zero host 3D command-stream (`virglrenderer`) attack surface.
    VirtioGpu2dSw,
    /// Confidential VMs restrict display strictly to `SW`/`VKMS` over encrypted DTLS/SRTP.
    CvmSwVkmsDtlsSrtp,
    /// Authenticated GUI stream forwarded via `waypipe` virtual loopback.
    WaypipeForward,
}

impl DisplayMode {
    #[must_use]
    pub const fn driver_name(self) -> &'static str {
        match self {
            Self::VirtioGpu2dSw => "virtio-gpu-2d-sw",
            Self::CvmSwVkmsDtlsSrtp => "vkms-cvm-dtls-srtp",
            Self::WaypipeForward => "waypipe-virtio-wl",
        }
    }

    /// Returns `true` when host GPU 3D command submission is strictly blocked.
    #[must_use]
    pub const fn host_3d_command_stream_disabled(self) -> bool {
        true
    }
}

/// Synthetic `/sys` entry projected into the guest namespace for device capability `0+1`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SysfsDescriptor {
    pub device_id: String,
    pub sys_path: String,
    pub dev_node_path: String,
    pub pci_bdf: String,
    pub driver: String,
    pub display_mode: DisplayMode,
    pub metrics: DeviceMetrics,
    pub node_bound: bool,
}

/// Handle referencing an immutable `/dev/*` capability stub independent of mutable symlink names.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DevStubHandle {
    pub logical_id: [u8; 16],
    pub device_id: String,
    pub stable_dev_node: String,
    pub current_alias: String,
    pub rename_generation: u64,
    pub arbiter_epoch: u64,
    pub revoked: bool,
}

/// Deterministic `udev` / topology notification emitted on synthetic device lifecycle events.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UdevEvent {
    Add {
        device_id: String,
        dev_node: String,
        sys_path: String,
        topology_seq: u64,
    },
    Remove {
        device_id: String,
        topology_seq: u64,
    },
    Rename {
        device_id: String,
        old_alias: String,
        new_alias: String,
        generation: u64,
    },
    TopologyChanged {
        session_id: [u8; 16],
        arbiter_epoch: u64,
        topology_seq: u64,
        /// Time the ranks have to acknowledge, counted by each receiver on its own `CLOCK_BOOTTIME`.
        grace_ttl_ms: u64,
    },
    TopologyAck {
        session_id: [u8; 16],
        arbiter_epoch: u64,
        topology_seq: u64,
    },
}

/// How many events a [`SysfsUdevRegistry`] keeps. The oldest one makes way for a new one, as in the receive buffer of a `udev` listener that does not read.
pub const EVENT_HISTORY: usize = 1024;

/// Registry holding synthetic `/sys` trees, rename-safe stubs, and the last [`EVENT_HISTORY`] `udev` events.
#[derive(Debug, Default)]
pub struct SysfsUdevRegistry {
    descriptors: BTreeMap<String, SysfsDescriptor>,
    stubs: BTreeMap<[u8; 16], DevStubHandle>,
    alias_to_logical_id: BTreeMap<String, [u8; 16]>,
    events: VecDeque<UdevEvent>,
}

impl SysfsUdevRegistry {
    pub fn register(&mut self, desc: SysfsDescriptor, topology_seq: u64) {
        self.push_event(UdevEvent::Add {
            device_id: desc.device_id.clone(),
            dev_node: desc.dev_node_path.clone(),
            sys_path: desc.sys_path.clone(),
            topology_seq,
        });
        self.descriptors.insert(desc.device_id.clone(), desc);
    }

    pub fn descriptor(&self, device_id: &str) -> FabricResult<&SysfsDescriptor> {
        self.descriptors
            .get(device_id)
            .ok_or_else(|| FabricError::NotFound(format!("unknown device '{device_id}'")))
    }

    pub fn descriptor_mut(&mut self, device_id: &str) -> FabricResult<&mut SysfsDescriptor> {
        self.descriptors
            .get_mut(device_id)
            .ok_or_else(|| FabricError::NotFound(format!("unknown device '{device_id}'")))
    }

    pub fn all_metrics(&self) -> Vec<DeviceMetrics> {
        self.descriptors
            .values()
            .map(|d| d.metrics.clone())
            .collect()
    }

    pub fn open_stub(
        &mut self,
        device_id: &str,
        arbiter_epoch: u64,
    ) -> FabricResult<DevStubHandle> {
        let desc = self
            .descriptors
            .get(device_id)
            .ok_or_else(|| FabricError::NotFound(format!("unknown device '{device_id}'")))?;

        let mut hasher = blake3::Hasher::new();
        hasher.update(b"fabric/devlease/stub");
        hasher.update(device_id.as_bytes());
        hasher.update(&arbiter_epoch.to_le_bytes());
        let digest = hasher.finalize();
        let mut logical_id = [0u8; 16];
        logical_id.copy_from_slice(&digest.as_bytes()[0..16]);

        let handle = DevStubHandle {
            logical_id,
            device_id: desc.device_id.clone(),
            stable_dev_node: desc.dev_node_path.clone(),
            current_alias: desc.dev_node_path.clone(),
            rename_generation: 0,
            arbiter_epoch,
            revoked: false,
        };
        self.alias_to_logical_id
            .insert(handle.current_alias.clone(), logical_id);
        self.stubs.insert(logical_id, handle.clone());
        Ok(handle)
    }

    /// Rename `/dev/*` symlink alias safely without invalidating open stub handles resolved by `logical_id`.
    pub fn rename_stub_alias(
        &mut self,
        logical_id: [u8; 16],
        new_alias: &str,
    ) -> FabricResult<DevStubHandle> {
        let stub = self
            .stubs
            .get_mut(&logical_id)
            .ok_or_else(|| FabricError::NotFound("stub handle not found".into()))?;
        if stub.revoked {
            return Err(FabricError::InvalidState(
                "cannot rename revoked device stub".into(),
            ));
        }
        let old_alias = stub.current_alias.clone();
        stub.current_alias = new_alias.to_string();
        stub.rename_generation = stub.rename_generation.saturating_add(1);
        let gen = stub.rename_generation;
        let device_id = stub.device_id.clone();
        let cloned = stub.clone();

        self.alias_to_logical_id.remove(&old_alias);
        self.alias_to_logical_id
            .insert(new_alias.to_string(), logical_id);
        self.push_event(UdevEvent::Rename {
            device_id,
            old_alias,
            new_alias: new_alias.to_string(),
            generation: gen,
        });
        Ok(cloned)
    }

    pub fn resolve_by_id(&self, logical_id: [u8; 16]) -> FabricResult<&DevStubHandle> {
        self.stubs
            .get(&logical_id)
            .ok_or_else(|| FabricError::NotFound("stub handle not found".into()))
    }

    /// Forget every stub that `keep` does not pick.
    pub fn retain_stubs(&mut self, keep: impl Fn(&DevStubHandle) -> bool) {
        self.stubs.retain(|_, stub| keep(stub));
        let stubs = &self.stubs;
        self.alias_to_logical_id
            .retain(|_, logical_id| stubs.contains_key(logical_id));
    }

    /// Whether a stub of `device_id` from `arbiter_epoch` is open.
    #[must_use]
    pub fn has_stub(&self, device_id: &str, arbiter_epoch: u64) -> bool {
        self.stubs
            .values()
            .any(|stub| stub.device_id == device_id && stub.arbiter_epoch == arbiter_epoch)
    }

    pub fn push_event(&mut self, event: UdevEvent) {
        if self.events.len() == EVENT_HISTORY {
            self.events.pop_front();
        }
        self.events.push_back(event);
    }

    pub fn drain_events(&mut self) -> Vec<UdevEvent> {
        std::mem::take(&mut self.events).into()
    }

    /// The last [`EVENT_HISTORY`] events, oldest first.
    pub fn events(&self) -> impl Iterator<Item = &UdevEvent> {
        self.events.iter()
    }

    /// Enforce safe virtual display policy (strictly disabling 3D command-stream forwarding).
    pub fn select_display_mode(is_cvm: bool, prefer_waypipe: bool) -> DisplayMode {
        if is_cvm {
            DisplayMode::CvmSwVkmsDtlsSrtp
        } else if prefer_waypipe {
            DisplayMode::WaypipeForward
        } else {
            DisplayMode::VirtioGpu2dSw
        }
    }
}
