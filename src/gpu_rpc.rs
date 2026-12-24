//! Device-host end of the GPU requests that a guest sends: CUDA driver calls and explicit Metal compute.

use std::sync::{Arc, Mutex};

use fabric_schema::guest_rpc::{CudaRpcOp, CudaRpcReply, GuestFleetReq, GuestFleetResp, RawBuffer};
use fabric_traits::{FabricError, FabricResult};

use crate::apple_runtime::ApplePreemptGate;
use crate::cuda::{CudaSession, MAX_REPLY_PAYLOAD_BYTES};
use crate::metal_compute::{run_metal_compute, MetalComputeJob, MetalComputeOutput};

/// Most bytes that CBOR uses for one `u32`.
const CBOR_U32_MAX_BYTES: usize = 5;

/// Threads of one group along the only axis of a [`GuestFleetReq::MetalCompute`] grid.
const VECTOR_THREADGROUP: usize = 256;

type OpenCuda = Box<dyn Fn() -> FabricResult<CudaSession> + Send + Sync>;

/// GPU service for one guest session. Dropping it frees what the session holds on the GPU.
pub struct GpuRpcSession {
    node_name: String,
    session_id: [u8; 16],
    preempt: Arc<ApplePreemptGate>,
    open_cuda: OpenCuda,
    /// Opened by the session's first CUDA call.
    cuda: Mutex<Option<Arc<CudaSession>>>,
}

impl GpuRpcSession {
    /// Serve `session_id` as `node_name` with this host's CUDA driver. Metal jobs are refused while `preempt` has the session paused for the machine's owner.
    #[must_use]
    pub fn new(
        node_name: impl Into<String>,
        session_id: [u8; 16],
        preempt: Arc<ApplePreemptGate>,
    ) -> Self {
        Self::with_cuda(node_name, session_id, preempt, CudaSession::open)
    }

    /// As [`Self::new`], with CUDA sessions that `open_cuda` creates.
    #[must_use]
    pub fn with_cuda(
        node_name: impl Into<String>,
        session_id: [u8; 16],
        preempt: Arc<ApplePreemptGate>,
        open_cuda: impl Fn() -> FabricResult<CudaSession> + Send + Sync + 'static,
    ) -> Self {
        Self {
            node_name: node_name.into(),
            session_id,
            preempt,
            open_cuda: Box::new(open_cuda),
            cuda: Mutex::new(None),
        }
    }

    /// Serve one request and wait for the GPU. Every failure of the service, and every request that is not for a GPU, is a [`GuestFleetResp::Error`].
    pub fn serve(&self, request: GuestFleetReq) -> GuestFleetResp {
        self.try_serve(request)
            .unwrap_or_else(|err| GuestFleetResp::Error {
                message: err.to_string(),
            })
    }

    fn try_serve(&self, request: GuestFleetReq) -> FabricResult<GuestFleetResp> {
        match request {
            GuestFleetReq::CudaRpc { op } => Ok(GuestFleetResp::CudaRpcResult {
                executed_on_node: self.node_name.clone(),
                reply: self.cuda(op)?,
            }),
            GuestFleetReq::MetalCompute {
                msl_source,
                fn_name,
                input_a_bits,
                input_b_bits,
            } => {
                let count = input_a_bits.len();
                if count != input_b_bits.len()
                    || count == 0
                    || count > MAX_REPLY_PAYLOAD_BYTES / CBOR_U32_MAX_BYTES
                {
                    return Err(FabricError::InvalidState(
                        "the two Metal inputs must be equally long, not empty, and fit in one reply"
                            .into(),
                    ));
                }
                let bytes = |bits: Vec<u32>| {
                    bits.into_iter()
                        .flat_map(u32::to_ne_bytes)
                        .collect::<Vec<u8>>()
                };
                let output = self.metal(&MetalComputeJob {
                    msl_source,
                    fn_name,
                    inputs: vec![bytes(input_a_bits), bytes(input_b_bits)],
                    output_lens: vec![count * size_of::<u32>()],
                    grid_dim: [count, 1, 1],
                    threadgroup_dim: [VECTOR_THREADGROUP, 1, 1],
                })?;
                Ok(GuestFleetResp::MetalComputeResult {
                    executed_on_node: self.node_name.clone(),
                    device_name: output.device_name,
                    output_bits: output
                        .outputs
                        .iter()
                        .flat_map(|bytes| bytes.as_chunks::<4>().0)
                        .map(|word| u32::from_ne_bytes(*word))
                        .collect(),
                })
            }
            GuestFleetReq::MetalComputeMulti {
                // The peer was chosen before the request reached this host.
                peer: _,
                msl_source,
                fn_name,
                input_buffers,
                output_buffer_lens,
                grid_dim,
                threadgroup_dim,
            } => {
                let output = self.metal(&MetalComputeJob {
                    msl_source,
                    fn_name,
                    inputs: input_buffers
                        .into_iter()
                        .map(|buffer| buffer.data)
                        .collect(),
                    output_lens: output_buffer_lens
                        .into_iter()
                        .map(|len| len as usize)
                        .collect(),
                    grid_dim: grid_dim.map(|dim| dim as usize),
                    threadgroup_dim: threadgroup_dim.map(|dim| dim as usize),
                })?;
                Ok(GuestFleetResp::MetalComputeMultiResult {
                    executed_on_node: self.node_name.clone(),
                    device_name: output.device_name,
                    outputs: output
                        .outputs
                        .into_iter()
                        .map(|data| RawBuffer { data })
                        .collect(),
                })
            }
            _ => Err(FabricError::Unsupported(
                "this request is not for a GPU".into(),
            )),
        }
    }

    fn metal(&self, job: &MetalComputeJob) -> FabricResult<MetalComputeOutput> {
        self.preempt.ensure_admissible(self.session_id)?;
        run_metal_compute(job)
    }

    fn cuda(&self, op: CudaRpcOp) -> FabricResult<CudaRpcReply> {
        let session = {
            let mut opened = self
                .cuda
                .lock()
                .map_err(|_| FabricError::Transport("cuda lock poisoned".into()))?;
            match &*opened {
                Some(session) => Arc::clone(session),
                None => Arc::clone(opened.insert(Arc::new((self.open_cuda)()?))),
            }
        };
        session.execute(op)
    }
}
