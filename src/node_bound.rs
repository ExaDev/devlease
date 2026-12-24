//! `node-bound` migration: the microVM moves to the host of a GPU, which then passes the device through with VFIO.

use async_trait::async_trait;
use fabric_schema::gpu::{GpuDispatchDecision, GpuDispatchPath};
use fabric_schema::identity::HostId;
use fabric_traits::{FabricError, FabricResult, NodeBoundHandler};

/// Outcome that the threads blocked in the `open` of a placeholder device node receive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaceholderRelease {
    /// The real device node is in place, so the `open` is retried against it.
    Retry,
    /// The device did not arrive, so the `open` fails.
    Failed,
}

/// Placeholder device node inside the guest, whose `open` blocks until the real device has arrived.
#[async_trait]
pub trait DevicePlaceholder: Send + Sync {
    /// Unlink the placeholder, so that the guest's `devtmpfs` can create the real node under the same name. Blocked openers stay blocked.
    async fn unlink(&self) -> FabricResult<()>;

    /// Wake every blocked opener with `outcome`.
    async fn release(&self, outcome: PlaceholderRelease) -> FabricResult<()>;
}

/// One microVM and the device it moves to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NodeBoundMigration {
    pub session_id: [u8; 16],
    /// Host that runs the microVM now.
    pub session_host: HostId,
    /// Address of the device on its own host.
    pub pci_bdf: String,
}

/// Carry out a [`GpuDispatchPath::NodeBoundVfioMigration`] decision.
///
/// The placeholder stays while the microVM moves, so that a process which opens it then waits as well. It is unlinked just before the device is attached, because `devtmpfs` does not replace a node that exists. A microVM that already runs on the device's host does not move. [`DevleaseEngine::record_migrated`](crate::DevleaseEngine::record_migrated) then tells the engine that arbitrates the device, which otherwise never unplugs it.
///
/// # Errors
///
/// [`FabricError::Denied`] when `decision` does not grant this path; nothing has then happened. Otherwise the error of the step that failed, after the blocked openers were released with [`PlaceholderRelease::Failed`]. A microVM that moved before the failure stays on the device's host, and its session keeps running without the device. The placeholder is still in place unless the attachment itself failed.
pub async fn migrate_node_bound(
    handler: &impl NodeBoundHandler,
    placeholder: &impl DevicePlaceholder,
    migration: &NodeBoundMigration,
    decision: GpuDispatchDecision,
) -> FabricResult<HostId> {
    let GpuDispatchDecision::Dispatch {
        device_host,
        path: GpuDispatchPath::NodeBoundVfioMigration,
    } = decision
    else {
        return Err(FabricError::Denied(format!(
            "node-bound migration is not what the GPU policy decided: {decision:?}"
        )));
    };
    match attach(handler, placeholder, migration, device_host).await {
        Ok(()) => {
            placeholder.release(PlaceholderRelease::Retry).await?;
            Ok(device_host)
        }
        Err(cause) => match placeholder.release(PlaceholderRelease::Failed).await {
            Ok(()) => Err(cause),
            Err(release) => Err(FabricError::Transport(format!(
                "{cause}; the blocked openers were not released either: {release}"
            ))),
        },
    }
}

async fn attach(
    handler: &impl NodeBoundHandler,
    placeholder: &impl DevicePlaceholder,
    migration: &NodeBoundMigration,
    device_host: HostId,
) -> FabricResult<()> {
    if device_host != migration.session_host {
        handler
            .evacuate_to_host(migration.session_id, device_host)
            .await?;
    }
    placeholder.unlink().await?;
    handler
        .vfio_hotplug(migration.session_id, &migration.pci_bdf, true)
        .await
}
