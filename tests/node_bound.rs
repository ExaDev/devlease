//! Order and failure handling of `node-bound` migration.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use devlease::node_bound::{
    migrate_node_bound, DevicePlaceholder, NodeBoundMigration, PlaceholderRelease,
};
use fabric_schema::gpu::{GpuDispatchDecision, GpuDispatchPath, GpuDispatchRefusal, GpuSandbox};
use fabric_schema::identity::HostId;
use fabric_traits::{FabricError, FabricResult, NodeBoundHandler};

const ORIGIN: HostId = HostId([1; 32]);
const DEVICE_HOST: HostId = HostId([2; 32]);
const SESSION: [u8; 16] = [7; 16];
const BDF: &str = "0000:01:00.0";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Step {
    Unlink,
    Evacuate(HostId),
    Hotplug(String, bool),
    Release(PlaceholderRelease),
}

#[derive(Clone, Default)]
struct Recorder {
    steps: Arc<Mutex<Vec<Step>>>,
    failing: Option<Step>,
}

impl Recorder {
    fn step(&self, step: Step) -> FabricResult<()> {
        self.steps.lock().unwrap().push(step.clone());
        if self.failing == Some(step) {
            return Err(FabricError::Transport("injected".into()));
        }
        Ok(())
    }

    fn steps(&self) -> Vec<Step> {
        self.steps.lock().unwrap().clone()
    }
}

#[async_trait]
impl DevicePlaceholder for Recorder {
    async fn unlink(&self) -> FabricResult<()> {
        self.step(Step::Unlink)
    }

    async fn release(&self, outcome: PlaceholderRelease) -> FabricResult<()> {
        self.step(Step::Release(outcome))
    }
}

#[async_trait]
impl NodeBoundHandler for Recorder {
    async fn evacuate_to_host(&self, session: [u8; 16], target: HostId) -> FabricResult<()> {
        assert_eq!(session, SESSION);
        self.step(Step::Evacuate(target))
    }

    async fn vfio_hotplug(&self, session: [u8; 16], bdf: &str, attach: bool) -> FabricResult<()> {
        assert_eq!(session, SESSION);
        self.step(Step::Hotplug(bdf.into(), attach))
    }

    async fn emit_resource_yield(&self, _: &str, _: &str) -> FabricResult<()> {
        unreachable!("a migration yields nothing")
    }

    async fn block_dormant_if_held(&self, _: [u8; 16]) -> FabricResult<bool> {
        unreachable!("a migration does not suspend the session")
    }
}

fn migration(session_host: HostId) -> NodeBoundMigration {
    NodeBoundMigration {
        session_id: SESSION,
        session_host,
        pci_bdf: BDF.into(),
    }
}

const fn decided(path: GpuDispatchPath) -> GpuDispatchDecision {
    GpuDispatchDecision::Dispatch {
        device_host: DEVICE_HOST,
        path,
    }
}

const NODE_BOUND: GpuDispatchDecision = decided(GpuDispatchPath::NodeBoundVfioMigration);

fn attach() -> Step {
    Step::Hotplug(BDF.into(), true)
}

#[tokio::test]
async fn the_microvm_moves_before_the_device_is_attached_and_openers_wake_last() {
    let recorder = Recorder::default();
    let host = migrate_node_bound(&recorder, &recorder, &migration(ORIGIN), NODE_BOUND)
        .await
        .unwrap();
    assert_eq!(host, DEVICE_HOST);
    assert_eq!(
        recorder.steps(),
        [
            Step::Unlink,
            Step::Evacuate(DEVICE_HOST),
            attach(),
            Step::Release(PlaceholderRelease::Retry)
        ]
    );
}

#[tokio::test]
async fn a_microvm_on_the_devices_host_does_not_move() {
    let recorder = Recorder::default();
    migrate_node_bound(&recorder, &recorder, &migration(DEVICE_HOST), NODE_BOUND)
        .await
        .unwrap();
    assert_eq!(
        recorder.steps(),
        [
            Step::Unlink,
            attach(),
            Step::Release(PlaceholderRelease::Retry)
        ]
    );
}

#[tokio::test]
async fn a_failed_step_stops_the_flow_and_fails_the_blocked_openers() {
    let flow = [Step::Unlink, Step::Evacuate(DEVICE_HOST), attach()];
    for (index, failing) in flow.iter().enumerate() {
        let recorder = Recorder {
            failing: Some(failing.clone()),
            ..Recorder::default()
        };
        assert_eq!(
            migrate_node_bound(&recorder, &recorder, &migration(ORIGIN), NODE_BOUND).await,
            Err(FabricError::Transport("injected".into()))
        );
        let mut expected = flow[..=index].to_vec();
        expected.push(Step::Release(PlaceholderRelease::Failed));
        assert_eq!(recorder.steps(), expected);
    }
}

#[tokio::test]
async fn no_other_decision_moves_a_microvm() {
    for decision in [
        decided(GpuDispatchPath::CudaApiRemoting),
        decided(GpuDispatchPath::MetalComputeRpc),
        decided(GpuDispatchPath::TrustedPoolSandbox {
            sandbox: GpuSandbox::LinuxBubblewrap,
        }),
        GpuDispatchDecision::Refuse {
            reason: GpuDispatchRefusal::ConfidentialWorkload,
        },
    ] {
        let recorder = Recorder::default();
        assert!(matches!(
            migrate_node_bound(&recorder, &recorder, &migration(ORIGIN), decision).await,
            Err(FabricError::Denied(_))
        ));
        assert_eq!(recorder.steps(), []);
    }
}
