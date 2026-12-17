//! Arbiter epoch 2-phase `topology_changed`/`topology_ack` coordination, 4-step
//! `resource_yield`/driver-C/R orchestration, and HRW malleable GPU gang placement.

use std::collections::BTreeMap;

use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_schema::lease::FencingToken;
use fabric_traits::{FabricError, FabricResult};
use serde::{Deserialize, Serialize};

/// Four deterministic stages of device suspension / driver Checkpoint-Restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum YieldPhase {
    PauseAndDrainQueues,
    DriverCheckpoint,
    DetachAndRebind,
    ResumeOrReattach,
}

impl YieldPhase {
    #[must_use]
    pub const fn as_label(self) -> &'static str {
        match self {
            Self::PauseAndDrainQueues => "pause-and-drain-queues",
            Self::DriverCheckpoint => "driver-checkpoint",
            Self::DetachAndRebind => "detach-and-rebind",
            Self::ResumeOrReattach => "resume-or-reattach",
        }
    }
}

/// Active 2-phase topology transition guarding against premature un-acked FD yanks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyTransition {
    pub session_id: [u8; 16],
    pub device_id: String,
    pub arbiter_epoch: u64,
    pub topology_seq: u64,
    pub issued_at_boot: BootTime,
    pub grace_ttl_ms: u64,
    pub acked: bool,
    pub fd_revoked: bool,
}

/// Enforces `arbiter_epoch` fences and guarantees zero un-acked FD yanks prior to `grace_ttl_ms`.
#[derive(Debug, Default)]
pub struct ArbiterEpochCoordinator {
    current_epoch: u64,
    topology_seq: u64,
    transitions: BTreeMap<([u8; 16], String), TopologyTransition>,
}

impl ArbiterEpochCoordinator {
    pub fn new(initial_epoch: u64) -> Self {
        Self {
            current_epoch: initial_epoch,
            topology_seq: 0,
            transitions: BTreeMap::new(),
        }
    }

    #[must_use]
    pub const fn current_epoch(&self) -> u64 {
        self.current_epoch
    }

    #[must_use]
    pub const fn topology_seq(&self) -> u64 {
        self.topology_seq
    }

    pub fn validate_epoch(&self, incoming_epoch: u64) -> FabricResult<()> {
        if incoming_epoch < self.current_epoch {
            return Err(FabricError::StaleFence {
                have: FencingToken {
                    persisted_gen: self.current_epoch,
                    seq: self.topology_seq,
                },
                incoming: FencingToken {
                    persisted_gen: incoming_epoch,
                    seq: 0,
                },
            });
        }
        Ok(())
    }

    pub fn advance_epoch(&mut self, next_epoch: u64) -> FabricResult<(u64, u64)> {
        if next_epoch <= self.current_epoch {
            return Err(FabricError::StaleFence {
                have: FencingToken {
                    persisted_gen: self.current_epoch,
                    seq: self.topology_seq,
                },
                incoming: FencingToken {
                    persisted_gen: next_epoch,
                    seq: self.topology_seq,
                },
            });
        }
        self.current_epoch = next_epoch;
        self.topology_seq = self.topology_seq.saturating_add(1);
        Ok((self.current_epoch, self.topology_seq))
    }

    /// Begin a 2-phase `topology_changed` notification requiring guest `topology_ack` or TTL expiry.
    pub fn begin_transition(
        &mut self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
        grace_ttl_ms: u64,
    ) -> TopologyTransition {
        self.current_epoch = self.current_epoch.saturating_add(1);
        self.topology_seq = self.topology_seq.saturating_add(1);
        let transition = TopologyTransition {
            session_id,
            device_id: device_id.to_string(),
            arbiter_epoch: self.current_epoch,
            topology_seq: self.topology_seq,
            issued_at_boot: now_boot,
            grace_ttl_ms,
            acked: false,
            fd_revoked: false,
        };
        self.transitions
            .insert((session_id, device_id.to_string()), transition.clone());
        transition
    }

    pub fn ack_topology(
        &mut self,
        session_id: [u8; 16],
        device_id: &str,
        arbiter_epoch: u64,
    ) -> FabricResult<()> {
        let key = (session_id, device_id.to_string());
        let tr = self.transitions.get_mut(&key).ok_or_else(|| {
            FabricError::NotFound("no active topology transition for session/device".into())
        })?;
        if arbiter_epoch != tr.arbiter_epoch {
            return Err(FabricError::StaleFence {
                have: FencingToken {
                    persisted_gen: tr.arbiter_epoch,
                    seq: tr.topology_seq,
                },
                incoming: FencingToken {
                    persisted_gen: arbiter_epoch,
                    seq: 0,
                },
            });
        }
        tr.acked = true;
        Ok(())
    }

    /// Enforce 2-phase contract: refuse un-acked FD revocation while `now_boot < issued + grace_ttl_ms`.
    pub fn revoke_after_ack_or_grace(
        &mut self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
    ) -> FabricResult<()> {
        let key = (session_id, device_id.to_string());
        if let Some(tr) = self.transitions.get_mut(&key) {
            let deadline = tr.issued_at_boot.saturating_add_ms(tr.grace_ttl_ms);
            if !tr.acked && !deadline.is_expired_at(now_boot) {
                return Err(FabricError::InvalidState(format!(
                    "refusing un-acked FD yank for device '{device_id}' inside grace_ttl_ms ({} < {})",
                    now_boot.as_millis(),
                    deadline.as_millis()
                )));
            }
            tr.fd_revoked = true;
        }
        Ok(())
    }
}

/// Coordinates malleable `HRW` accelerator gang membership across hot-add / hot-remove transitions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HrwGangCoordinator {
    pub gang_id: [u8; 16],
    pub epoch: u64,
    pub members: Vec<HostId>,
}

impl HrwGangCoordinator {
    pub fn new(gang_id: [u8; 16], initial_members: Vec<HostId>) -> Self {
        Self {
            gang_id,
            epoch: 1,
            members: initial_members,
        }
    }

    /// Deterministic Rendezvous (HRW) score over `(gang_id, epoch, host_id)`.
    #[must_use]
    pub fn rank_members(&self) -> Vec<HostId> {
        let mut scored: Vec<([u8; 32], HostId)> = self
            .members
            .iter()
            .copied()
            .map(|h| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"fabric/devlease/gang-hrw");
                hasher.update(&self.gang_id);
                hasher.update(&h.0);
                (*hasher.finalize().as_bytes(), h)
            })
            .collect();
        scored.sort_by_key(|a| std::cmp::Reverse(a.0));
        scored.into_iter().map(|(_, h)| h).collect()
    }

    pub fn hot_add(&mut self, host: HostId) -> u64 {
        if !self.members.contains(&host) {
            self.members.push(host);
            self.epoch = self.epoch.saturating_add(1);
        }
        self.epoch
    }

    pub fn hot_remove(&mut self, host: HostId) -> u64 {
        let before = self.members.len();
        self.members.retain(|h| *h != host);
        if self.members.len() != before {
            self.epoch = self.epoch.saturating_add(1);
        }
        self.epoch
    }
}
