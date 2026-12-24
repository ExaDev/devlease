//! Explicit Metal compute on this Mac's GPU: shader source, input buffers and output sizes in, output buffers out.

use fabric_traits::{FabricError, FabricResult};

use crate::cuda::MAX_REPLY_PAYLOAD_BYTES;

/// Buffers that one Metal kernel can take.
pub const MAX_KERNEL_BUFFERS: usize = 31;

/// One compute kernel run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalComputeJob {
    pub msl_source: String,
    pub fn_name: String,
    /// Contents of `[[buffer(0)]]` and up.
    pub inputs: Vec<Vec<u8>>,
    /// Sizes in bytes of the zeroed output buffers, which follow the inputs.
    pub output_lens: Vec<usize>,
    pub grid_dim: [usize; 3],
    /// Wanted threadgroup size. It is reduced to what the grid and the GPU allow.
    pub threadgroup_dim: [usize; 3],
}

/// What a kernel produced.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MetalComputeOutput {
    pub device_name: String,
    pub outputs: Vec<Vec<u8>>,
}

/// Compile the job's kernel and run it on the default GPU. Blocks until the GPU has finished.
///
/// Jobs run one at a time in this process, because the buffers of concurrent ones would share an address space in which a kernel is not confined to its own.
///
/// # Errors
///
/// [`FabricError::InvalidState`] when the job is malformed, too large for one RPC reply, does not compile, or fails on the GPU, and [`FabricError::Unsupported`] when this host has no Metal GPU.
pub fn run_metal_compute(job: &MetalComputeJob) -> FabricResult<MetalComputeOutput> {
    if job.output_lens.is_empty() || job.grid_dim.contains(&0) {
        return Err(FabricError::InvalidState(
            "a Metal job needs an output buffer and a grid without a zero dimension".into(),
        ));
    }
    if job.inputs.len() + job.output_lens.len() > MAX_KERNEL_BUFFERS {
        return Err(FabricError::InvalidState(format!(
            "a Metal kernel takes at most {MAX_KERNEL_BUFFERS} buffers"
        )));
    }
    let output_bytes = job
        .output_lens
        .iter()
        .try_fold(0_usize, |sum, len| sum.checked_add(*len));
    if output_bytes.is_none_or(|bytes| bytes > MAX_REPLY_PAYLOAD_BYTES) {
        return Err(FabricError::InvalidState(format!(
            "Metal outputs exceed {MAX_REPLY_PAYLOAD_BYTES} bytes"
        )));
    }
    run(job)
}

#[cfg(not(target_os = "macos"))]
fn run(_job: &MetalComputeJob) -> FabricResult<MetalComputeOutput> {
    Err(FabricError::Unsupported("Metal needs macOS".into()))
}

#[cfg(target_os = "macos")]
fn run(job: &MetalComputeJob) -> FabricResult<MetalComputeOutput> {
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::Mutex;

    use objc2_foundation::NSString;
    use objc2_metal::{
        MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
        MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice,
        MTLFunction, MTLFunctionType, MTLLibrary, MTLResourceOptions, MTLSize,
    };

    static GPU: Mutex<()> = Mutex::new(());

    let rejected = |what: &str, why: String| FabricError::InvalidState(format!("{what}: {why}"));
    let refused = |what: &str| FabricError::Transport(format!("Metal did not create a {what}"));
    let size = |[width, height, depth]: [usize; 3]| MTLSize {
        width,
        height,
        depth,
    };

    let device = MTLCreateSystemDefaultDevice()
        .ok_or_else(|| FabricError::Unsupported("this Mac has no Metal GPU".into()))?;
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(&job.msl_source), None)
        .map_err(|err| rejected("compile the Metal source", err.to_string()))?;
    let function = library
        .newFunctionWithName(&NSString::from_str(&job.fn_name))
        .filter(|function| function.functionType() == MTLFunctionType::Kernel)
        .ok_or_else(|| rejected("find the Metal kernel", job.fn_name.clone()))?;
    let pipeline = device
        .newComputePipelineStateWithFunction_error(&function)
        .map_err(|err| rejected("prepare the Metal kernel", err.to_string()))?;

    let _one_job = GPU
        .lock()
        .map_err(|_| FabricError::Transport("a Metal job panicked".into()))?;
    let queue = device
        .newCommandQueue()
        .ok_or_else(|| refused("command queue"))?;
    let commands = queue
        .commandBuffer()
        .ok_or_else(|| refused("command buffer"))?;
    let encoder = commands
        .computeCommandEncoder()
        .ok_or_else(|| refused("compute encoder"))?;
    encoder.setComputePipelineState(&pipeline);

    let options = MTLResourceOptions::StorageModeShared;
    let mut index = 0;
    for input in &job.inputs {
        let buffer = if input.is_empty() {
            // Metal has no empty buffer, and the index must stay taken.
            device.newBufferWithLength_options(1, options)
        } else {
            let bytes: NonNull<c_void> = NonNull::from(input.as_slice()).cast();
            // SAFETY: Metal copies `input.len()` bytes from the live slice during the call.
            unsafe { device.newBufferWithBytes_length_options(bytes, input.len(), options) }
        }
        .ok_or_else(|| refused("input buffer"))?;
        // SAFETY: `index` is below `MAX_KERNEL_BUFFERS`, and the command buffer keeps the buffer alive.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&buffer), 0, index) };
        index += 1;
    }
    let mut outputs = Vec::with_capacity(job.output_lens.len());
    for len in &job.output_lens {
        let buffer = device
            .newBufferWithLength_options((*len).max(1), options)
            .ok_or_else(|| refused("output buffer"))?;
        // SAFETY: as for the inputs.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&buffer), 0, index) };
        index += 1;
        outputs.push((buffer, *len));
    }

    let mut group = [1; 3];
    let mut threads_left = pipeline.maxTotalThreadsPerThreadgroup();
    let device_max = device.maxThreadsPerThreadgroup();
    let axis_max = [device_max.width, device_max.height, device_max.depth];
    for axis in 0..3 {
        group[axis] = job.threadgroup_dim[axis]
            .min(job.grid_dim[axis])
            .min(axis_max[axis])
            .min(threads_left)
            .max(1);
        threads_left /= group[axis];
    }
    encoder.dispatchThreads_threadsPerThreadgroup(size(job.grid_dim), size(group));
    encoder.endEncoding();
    commands.commit();
    commands.waitUntilCompleted();
    if commands.status() != MTLCommandBufferStatus::Completed {
        let why = commands
            .error()
            .map_or_else(|| "no reason given".into(), |err| err.to_string());
        return Err(rejected("run the Metal kernel", why));
    }

    Ok(MetalComputeOutput {
        device_name: device.name().to_string(),
        outputs: outputs
            .into_iter()
            .map(|(buffer, len)| {
                let mut bytes = vec![0; len];
                // SAFETY: the buffer is CPU-visible, holds at least `len` bytes, and the GPU has finished with it.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        buffer.contents().as_ptr().cast(),
                        bytes.as_mut_ptr(),
                        len,
                    );
                }
                bytes
            })
            .collect(),
    })
}
