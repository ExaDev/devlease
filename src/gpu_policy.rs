//! GPU dispatch policy: the one place that decides whether a GPU workload runs, on which host and through which path.
//!
//! [`decide_gpu_dispatch`] is a pure function of the workload, its session and the hosts that report a GPU. Its result is a [`GpuDispatchDecision`], which has no variant for running a process on a bare host, so no caller can fall back to one. Callers carry the decision out or fail, and never choose another path.

use std::io::{self, Read};

use fabric_schema::gpu::{GpuDispatchDecision, GpuDispatchPath, GpuDispatchRefusal, GpuSandbox};
use fabric_schema::identity::HostId;
use fabric_schema::runtime::{
    AttestationProfile, CheckpointAbi, IsolationClass, RuntimeCapabilities, RuntimeId,
};
use fabric_schema::SchemaError;

/// Longest ELF prefix that [`classify_cuda_elf`] reads.
pub const ELF_SCAN_LIMIT_BYTES: u64 = 4 * 1024 * 1024;

const ELF_MAGIC: &[u8] = b"\x7fELF";

/// Names whose presence in an executable shows that it needs the vendor's own CUDA libraries: managed or registered memory, private export tables, a statically linked runtime, or a library that uses them.
pub const NODE_BOUND_CUDA_MARKERS: &[&str] = &[
    "cudaMallocManaged",
    "cudaHostAlloc",
    "cuMemHostRegister",
    "cuGetExportTable",
    "libcudart_static",
    "libcudnn",
    "libcublas",
    "libnccl",
    "libtorch_cuda",
    "libnvrtc",
];

/// How much of CUDA a process uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CudaApiSurface {
    /// Device memory is reached only through explicit copies, so each call can be carried to another host.
    ExplicitCopy,
    /// The process shares memory with the device or calls the vendor's private interfaces, so it has to run on the device's host.
    FullStack,
}

/// Classify a CUDA executable before it is started.
///
/// `declared_node_bound` is the workload's declared policy. It is authoritative, and the executable is then not read. Otherwise the first [`ELF_SCAN_LIMIT_BYTES`] of the executable are searched for [`NODE_BOUND_CUDA_MARKERS`]. The search is a best effort: an executable that loads such a library at run time looks like [`CudaApiSurface::ExplicitCopy`], and its unsupported calls then fail with `CUDA_ERROR_NOT_SUPPORTED`.
///
/// # Errors
///
/// Any error of `executable` while it is read.
pub fn classify_cuda_elf(
    declared_node_bound: bool,
    executable: impl Read,
) -> io::Result<CudaApiSurface> {
    if declared_node_bound {
        return Ok(CudaApiSurface::FullStack);
    }
    let mut prefix = Vec::new();
    let mut executable = executable.take(ELF_SCAN_LIMIT_BYTES);
    executable
        .by_ref()
        .take(ELF_MAGIC.len() as u64)
        .read_to_end(&mut prefix)?;
    if prefix != ELF_MAGIC {
        return Ok(CudaApiSurface::ExplicitCopy);
    }
    executable.read_to_end(&mut prefix)?;
    let node_bound = NODE_BOUND_CUDA_MARKERS.iter().any(|marker| {
        prefix
            .windows(marker.len())
            .any(|window| window == marker.as_bytes())
    });
    Ok(if node_bound {
        CudaApiSurface::FullStack
    } else {
        CudaApiSurface::ExplicitCopy
    })
}

/// What a workload asks of a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuWorkload {
    /// A process that calls CUDA.
    Cuda(CudaApiSurface),
    /// Explicit Metal shader source with its buffers.
    MetalCompute,
    /// A macOS process that calls Metal itself.
    MetalProcess,
}

impl GpuWorkload {
    const fn api(self) -> GpuApi {
        match self {
            Self::Cuda(_) => GpuApi::Cuda,
            Self::MetalCompute | Self::MetalProcess => GpuApi::Metal,
        }
    }
}

/// Programming interface of a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuApi {
    Cuda,
    Metal,
}

/// Who drives a GPU on its host.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBinding {
    /// The host's own driver, which processes on that host share.
    HostDriver {
        /// Sandbox that the host has probed as working, from [`crate::gpu_sandbox::ProbedSandbox::kind`].
        sandbox: Option<GpuSandbox>,
    },
    /// `vfio-pci`, which gives the whole device to one microVM.
    VfioPci {
        /// The device has proved its identity and confidential mode over SPDM, so a confidential microVM may use it.
        attested: bool,
    },
}

/// One GPU that a reachable host offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuOffer {
    pub host_id: HostId,
    pub api: GpuApi,
    pub binding: GpuBinding,
    pub free_vram_bytes: u64,
    /// GPU workloads that the host runs now.
    pub inflight: u32,
}

/// Session that a workload belongs to.
#[derive(Debug, Clone, Copy)]
pub struct GpuSession<'a> {
    /// Host that runs the session now.
    pub host_id: HostId,
    pub runtime: &'a RuntimeCapabilities,
    /// Profile that the session is bound to, which can be stricter than the runtime's default.
    pub attestation: &'a AttestationProfile,
    /// Every tenant of the session's pool trusts the others. A multi-tenant pool is not trusted.
    pub pool_trusted: bool,
    /// The workload asked for a shared host GPU through `FABRIC_GPU_NATIVE`.
    pub native_opt_in: bool,
    /// The TEE can export the session's private memory and import it on the device's host.
    pub confidential_state_importable: bool,
}

impl GpuSession<'_> {
    fn is_confidential(&self) -> Result<bool, SchemaError> {
        Ok(matches!(
            self.attestation,
            AttestationProfile::HardwareTeeQuote { .. }
        ) || self.runtime.isolation_class()? == Some(IsolationClass::ConfidentialVm))
    }

    /// Whether the session can run on `device_host` with a device passed through to it.
    fn can_attach_vfio_on(
        &self,
        device_host: HostId,
        confidential: bool,
    ) -> Result<bool, SchemaError> {
        if self.runtime.runtime_id.as_str() != RuntimeId::CORE_KVM {
            return Ok(false);
        }
        if device_host == self.host_id {
            return Ok(true);
        }
        Ok(self.runtime.checkpoint_abi() == CheckpointAbi::KvmDirtyRam
            && self.runtime.same_host_restore_only()? != Some(true)
            && (!confidential || self.confidential_state_importable))
    }
}

/// Decide how `workload` reaches a GPU with at least `required_vram_bytes` free.
///
/// The paths, in order of preference:
///
/// 1. The process sandbox on a shared host GPU, if the workload opted in, its pool is trusted and it is bound to [`AttestationProfile::SignedArtifactOnly`].
/// 2. The Metal compute RPC for explicit Metal requests, or CUDA API remoting for a process with an explicit-copy surface.
/// 3. VFIO passthrough after the microVM has moved to the device's host.
///
/// A confidential session gets path 3 alone, and only with an attested device, because every other path shows its data to a host. Within a path the host with the fewest workloads wins, then the one with the most free memory, then the lowest `host_id`, so that every member decides the same.
///
/// # Errors
///
/// [`SchemaError::CborDecode`] when the runtime's capabilities are malformed.
pub fn decide_gpu_dispatch(
    workload: GpuWorkload,
    required_vram_bytes: u64,
    session: &GpuSession<'_>,
    offers: &[GpuOffer],
) -> Result<GpuDispatchDecision, SchemaError> {
    let offers: Vec<&GpuOffer> = offers
        .iter()
        .filter(|offer| offer.api == workload.api() && offer.free_vram_bytes >= required_vram_bytes)
        .collect();
    if offers.is_empty() {
        return Ok(refuse(GpuDispatchRefusal::NoEligibleDevice));
    }

    let confidential = session.is_confidential()?;
    if !confidential {
        let sandbox_allowed = session.native_opt_in && allows_sandbox(session);
        if sandbox_allowed && workload != GpuWorkload::MetalCompute {
            if let Some((host, sandbox)) = best(&offers, |offer| match offer.binding {
                GpuBinding::HostDriver { sandbox } => sandbox,
                GpuBinding::VfioPci { .. } => None,
            }) {
                return Ok(dispatch(
                    host,
                    GpuDispatchPath::TrustedPoolSandbox { sandbox },
                ));
            }
        }
        let rpc = match workload {
            GpuWorkload::MetalCompute => Some(GpuDispatchPath::MetalComputeRpc),
            GpuWorkload::Cuda(CudaApiSurface::ExplicitCopy) => {
                Some(GpuDispatchPath::CudaApiRemoting)
            }
            GpuWorkload::Cuda(CudaApiSurface::FullStack) | GpuWorkload::MetalProcess => None,
        };
        if let Some(path) = rpc {
            if let Some((host, ())) = best(&offers, |offer| {
                matches!(offer.binding, GpuBinding::HostDriver { .. }).then_some(())
            }) {
                return Ok(dispatch(host, path));
            }
        }
    }

    let mut passthrough = Vec::new();
    for offer in &offers {
        if let GpuBinding::VfioPci { attested } = offer.binding {
            if (attested || !confidential)
                && session.can_attach_vfio_on(offer.host_id, confidential)?
            {
                passthrough.push(*offer);
            }
        }
    }
    if let Some((host, ())) = best(&passthrough, |_| Some(())) {
        return Ok(dispatch(host, GpuDispatchPath::NodeBoundVfioMigration));
    }

    let shared_gpu_left = offers
        .iter()
        .any(|offer| matches!(offer.binding, GpuBinding::HostDriver { .. }));
    Ok(refuse(if confidential {
        GpuDispatchRefusal::ConfidentialWorkload
    } else if !shared_gpu_left {
        GpuDispatchRefusal::NoEligibleDevice
    } else if session.native_opt_in && allows_sandbox(session) {
        GpuDispatchRefusal::SandboxUnavailable
    } else {
        GpuDispatchRefusal::PoolNotTrusted
    }))
}

fn allows_sandbox(session: &GpuSession<'_>) -> bool {
    session.pool_trusted && *session.attestation == AttestationProfile::SignedArtifactOnly
}

fn best<T>(offers: &[&GpuOffer], accept: impl Fn(&GpuOffer) -> Option<T>) -> Option<(HostId, T)> {
    offers
        .iter()
        .filter_map(|offer| accept(offer).map(|value| (offer, value)))
        .min_by_key(|(offer, _)| {
            (
                offer.inflight,
                std::cmp::Reverse(offer.free_vram_bytes),
                offer.host_id,
            )
        })
        .map(|(offer, value)| (offer.host_id, value))
}

const fn dispatch(device_host: HostId, path: GpuDispatchPath) -> GpuDispatchDecision {
    GpuDispatchDecision::Dispatch { device_host, path }
}

const fn refuse(reason: GpuDispatchRefusal) -> GpuDispatchDecision {
    GpuDispatchDecision::Refuse { reason }
}
