//! Arbiter epoch 2-phase `topology_changed`/`topology_ack` coordination, 4-step
//! `resource_yield`/driver-C/R orchestration, and HRW malleable GPU gang placement.

use std::collections::{BTreeMap, BTreeSet};

use fabric_schema::clock::BootTime;
use fabric_schema::identity::HostId;
use fabric_schema::lease::FencingToken;
use fabric_traits::{FabricError, FabricResult};
use minicbor::{Decode, Encode};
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

/// Direction of a device topology change.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Encode, Decode)]
#[cbor(index_only)]
pub enum DeviceDelta {
    /// The device joins the ranks. Nothing is torn down.
    #[n(0)]
    Added,
    /// The device leaves the ranks. No rank loses it before every rank acknowledged, or before the grace period ends.
    #[n(1)]
    Removed,
}

/// One announced topology change and the ranks that still have to acknowledge it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TopologyTransition {
    pub device_id: String,
    pub delta: DeviceDelta,
    pub arbiter_epoch: u64,
    pub topology_seq: u64,
    pub issued_at_boot: BootTime,
    pub grace_ttl_ms: u64,
    /// Ranks that take part, departing and surviving alike.
    pub ranks: BTreeSet<[u8; 16]>,
    /// Ranks that have not acknowledged `(arbiter_epoch, topology_seq)`.
    pub awaiting: BTreeSet<[u8; 16]>,
    /// Ranks whose descriptors are gone. The transition ends when it holds every rank.
    pub revoked: BTreeSet<[u8; 16]>,
}

impl TopologyTransition {
    /// End of the grace period on the local `CLOCK_BOOTTIME`.
    pub const fn deadline(&self) -> BootTime {
        self.issued_at_boot.saturating_add_ms(self.grace_ttl_ms)
    }

    /// Whether the first phase is over at `now_boot`, so that a removed device may be torn down.
    pub fn may_tear_down(&self, now_boot: BootTime) -> bool {
        self.awaiting.is_empty() || self.deadline().is_expired_at(now_boot)
    }

    /// Whether the rank `session_id` loses `device_id` by this change.
    fn takes_from(&self, session_id: [u8; 16], device_id: &str) -> bool {
        self.device_id == device_id
            && self.delta == DeviceDelta::Removed
            && self.ranks.contains(&session_id)
    }
}

/// Fences device topology changes by `(arbiter_epoch, topology_seq)`.
///
/// Each change takes the next `topology_seq`. The epoch advances only when another arbiter takes over, so an acknowledgement has to name both.
#[derive(Debug, Default)]
pub struct ArbiterEpochCoordinator {
    current_epoch: u64,
    topology_seq: u64,
    /// Transitions in progress, by `topology_seq`.
    transitions: BTreeMap<u64, TopologyTransition>,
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

    fn stale(&self, persisted_gen: u64, seq: u64) -> FabricError {
        FabricError::StaleFence {
            have: FencingToken {
                persisted_gen: self.current_epoch,
                seq: self.topology_seq,
            },
            incoming: FencingToken { persisted_gen, seq },
        }
    }

    pub fn validate_epoch(&self, incoming_epoch: u64) -> FabricResult<()> {
        if incoming_epoch < self.current_epoch {
            return Err(self.stale(incoming_epoch, 0));
        }
        Ok(())
    }

    /// Take over as arbiter under `next_epoch`, after collecting `highest_rank_seq` from the active ranks.
    ///
    /// Transitions in progress are announced again under the new epoch with a new `topology_seq` and a full grace period from `now_boot`, because an acknowledgement of the old epoch no longer counts. They are returned in order for the caller to send.
    ///
    /// # Errors
    ///
    /// [`FabricError::StaleFence`] unless `next_epoch` is above the current one.
    pub fn advance_epoch(
        &mut self,
        next_epoch: u64,
        highest_rank_seq: u64,
        now_boot: BootTime,
    ) -> FabricResult<Vec<TopologyTransition>> {
        if next_epoch <= self.current_epoch {
            return Err(self.stale(next_epoch, highest_rank_seq));
        }
        self.current_epoch = next_epoch;
        self.topology_seq = self.topology_seq.max(highest_rank_seq);
        let interrupted = std::mem::take(&mut self.transitions);
        Ok(interrupted
            .into_values()
            .map(|old| {
                let ranks = old.ranks.difference(&old.revoked).copied().collect();
                self.begin_transition(ranks, &old.device_id, old.delta, now_boot, old.grace_ttl_ms)
            })
            .collect())
    }

    /// Announce a topology change to `ranks`, all of which have to acknowledge it. With no rank there is nothing to wait for, so the change is complete at once.
    pub fn begin_transition(
        &mut self,
        ranks: BTreeSet<[u8; 16]>,
        device_id: &str,
        delta: DeviceDelta,
        now_boot: BootTime,
        grace_ttl_ms: u64,
    ) -> TopologyTransition {
        self.topology_seq = self.topology_seq.saturating_add(1);
        let transition = TopologyTransition {
            device_id: device_id.to_string(),
            delta,
            arbiter_epoch: self.current_epoch,
            topology_seq: self.topology_seq,
            issued_at_boot: now_boot,
            grace_ttl_ms,
            awaiting: ranks.clone(),
            ranks,
            revoked: BTreeSet::new(),
        };
        if !transition.ranks.is_empty() {
            self.transitions
                .insert(self.topology_seq, transition.clone());
        }
        transition
    }

    /// Transition announced as `topology_seq`, while it is in progress.
    #[must_use]
    pub fn transition(&self, topology_seq: u64) -> Option<&TopologyTransition> {
        self.transitions.get(&topology_seq)
    }

    /// Whether no removal of `device_id` still waits for a rank at `now_boot`.
    #[must_use]
    pub fn may_tear_down(&self, device_id: &str, now_boot: BootTime) -> bool {
        self.transitions
            .values()
            .filter(|tr| tr.device_id == device_id && tr.delta == DeviceDelta::Removed)
            .all(|tr| tr.may_tear_down(now_boot))
    }

    /// Whether `device_id` is on its way out.
    #[must_use]
    pub fn is_draining(&self, device_id: &str) -> bool {
        self.transitions
            .values()
            .any(|tr| tr.device_id == device_id && tr.delta == DeviceDelta::Removed)
    }

    /// Record that the rank `session_id` acknowledged the change `(arbiter_epoch, seq)` of `device_id`.
    ///
    /// # Errors
    ///
    /// [`FabricError::StaleFence`] when `(arbiter_epoch, seq)` is not the pair of a transition in progress, and [`FabricError::NotFound`] when that transition is about another device or does not include the rank.
    pub fn ack_topology(
        &mut self,
        session_id: [u8; 16],
        device_id: &str,
        arbiter_epoch: u64,
        seq: u64,
    ) -> FabricResult<()> {
        let stale = self.stale(arbiter_epoch, seq);
        if arbiter_epoch != self.current_epoch {
            return Err(stale);
        }
        let tr = self.transitions.get_mut(&seq).ok_or(stale)?;
        if tr.device_id != device_id || !tr.ranks.contains(&session_id) {
            return Err(FabricError::NotFound(format!(
                "topology change {seq} does not include this rank on device '{device_id}'"
            )));
        }
        tr.awaiting.remove(&session_id);
        if tr.delta == DeviceDelta::Added && tr.awaiting.is_empty() {
            self.transitions.remove(&seq);
        }
        Ok(())
    }

    /// End the addition `topology_seq` when every rank has acknowledged it or its grace period is over, and return the ranks that stayed silent.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while a rank may still acknowledge, and for a removal, which ends when its ranks lose the device.
    pub fn finish_addition(
        &mut self,
        topology_seq: u64,
        now_boot: BootTime,
    ) -> FabricResult<BTreeSet<[u8; 16]>> {
        let Some(tr) = self.transitions.get(&topology_seq) else {
            return Ok(BTreeSet::new());
        };
        if tr.delta != DeviceDelta::Added || !tr.may_tear_down(now_boot) {
            return Err(FabricError::InvalidState(format!(
                "topology change {topology_seq} is still in progress"
            )));
        }
        let silent = tr.awaiting.clone();
        self.transitions.remove(&topology_seq);
        Ok(silent)
    }

    /// Whether [`Self::revoke_after_ack_or_grace`] would succeed, without a change.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while a rank has still to acknowledge the removal and its grace period is running.
    pub fn check_revocable(
        &self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
    ) -> FabricResult<()> {
        if let Some(tr) = self
            .transitions
            .values()
            .find(|tr| tr.takes_from(session_id, device_id) && !tr.may_tear_down(now_boot))
        {
            return Err(FabricError::InvalidState(format!(
                "refusing to take device '{device_id}' from a rank: {} ranks have not acknowledged and the grace period runs until {} ms",
                tr.awaiting.len(),
                tr.deadline().as_millis()
            )));
        }
        Ok(())
    }

    /// Second phase: record that the rank `session_id` no longer has `device_id`.
    ///
    /// A rank that detaches of its own accord, with no removal announced to it, needs no acknowledgement.
    ///
    /// # Errors
    ///
    /// [`FabricError::InvalidState`] while a rank has still to acknowledge the removal and its grace period is running.
    pub fn revoke_after_ack_or_grace(
        &mut self,
        session_id: [u8; 16],
        device_id: &str,
        now_boot: BootTime,
    ) -> FabricResult<()> {
        self.check_revocable(session_id, device_id, now_boot)?;
        self.transitions.retain(|_, tr| {
            if tr.takes_from(session_id, device_id) {
                tr.revoked.insert(session_id);
            }
            tr.revoked != tr.ranks
        });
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

    /// Members in rendezvous (HRW) order for `epoch`, highest score over `(gang_id, epoch, host_id)` first.
    ///
    /// The caller names the epoch, so hosts that have not all seen the newest membership still agree on the order of one epoch.
    pub fn rank_members(&self, epoch: u64) -> Vec<HostId> {
        let mut scored: Vec<([u8; 32], HostId)> = self
            .members
            .iter()
            .copied()
            .map(|h| {
                let mut hasher = blake3::Hasher::new();
                hasher.update(b"fabric/devlease/gang-hrw");
                hasher.update(&self.gang_id);
                hasher.update(&epoch.to_be_bytes());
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
