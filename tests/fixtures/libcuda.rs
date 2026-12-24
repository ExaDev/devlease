//! Stand-in for the NVIDIA driver library, with the entry points and calling convention that `cuda_driver` uses. Device memory is host memory, and one built-in kernel adds two vectors of `f32`.

#![allow(non_snake_case, clippy::missing_safety_doc)]

use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{c_char, c_void, CStr};
use std::sync::Mutex;

const TOTAL_BYTES: usize = 1 << 20;
const INVALID_VALUE: i32 = 1;
const NOT_INITIALIZED: i32 = 3;
const INVALID_CONTEXT: i32 = 201;
const NOT_FOUND: i32 = 500;

const VEC_ADD: usize = 1;
const GREEDY: usize = 2;

struct State {
    initialized: bool,
    contexts: usize,
    /// Owning context and storage of each allocation, by device address.
    memory: BTreeMap<u64, (usize, Vec<u8>)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    initialized: false,
    contexts: 0,
    memory: BTreeMap::new(),
});

thread_local!(static CURRENT: Cell<usize> = const { Cell::new(0) });

fn with_context(run: impl FnOnce(usize, &mut State) -> i32) -> i32 {
    let context = CURRENT.get();
    if context == 0 {
        return INVALID_CONTEXT;
    }
    run(context, &mut STATE.lock().unwrap())
}

fn bytes(state: &mut State, ptr: u64, len: usize) -> Option<&mut [u8]> {
    let (start, (_, data)) = state.memory.range_mut(..=ptr).next_back()?;
    let offset = (ptr - start) as usize;
    data.get_mut(offset..offset.checked_add(len)?)
}

#[no_mangle]
pub extern "C" fn cuInit(_flags: u32) -> i32 {
    STATE.lock().unwrap().initialized = true;
    0
}

#[no_mangle]
pub unsafe extern "C" fn cuDeviceGet(device: *mut i32, ordinal: i32) -> i32 {
    if !STATE.lock().unwrap().initialized {
        return NOT_INITIALIZED;
    }
    *device = ordinal;
    0
}

#[no_mangle]
pub unsafe extern "C" fn cuCtxCreate_v2(context: *mut usize, _flags: u32, _device: i32) -> i32 {
    let mut state = STATE.lock().unwrap();
    state.contexts += 1;
    CURRENT.set(state.contexts);
    *context = state.contexts;
    0
}

#[no_mangle]
pub extern "C" fn cuCtxDestroy_v2(context: usize) -> i32 {
    STATE
        .lock()
        .unwrap()
        .memory
        .retain(|_, (owner, _)| *owner != context);
    0
}

#[no_mangle]
pub extern "C" fn cuCtxSynchronize() -> i32 {
    with_context(|_, _| 0)
}

#[no_mangle]
pub unsafe extern "C" fn cuMemAlloc_v2(ptr: *mut u64, len: usize) -> i32 {
    with_context(|context, state| {
        if len == 0 {
            return INVALID_VALUE;
        }
        let data = vec![0; len];
        let address = data.as_ptr() as u64;
        state.memory.insert(address, (context, data));
        *ptr = address;
        0
    })
}

#[no_mangle]
pub extern "C" fn cuMemFree_v2(ptr: u64) -> i32 {
    with_context(|_, state| match state.memory.remove(&ptr) {
        Some(_) => 0,
        None => INVALID_VALUE,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemGetInfo_v2(free: *mut usize, total: *mut usize) -> i32 {
    with_context(|_, state| {
        let used: usize = state.memory.values().map(|(_, data)| data.len()).sum();
        *free = TOTAL_BYTES - used;
        *total = TOTAL_BYTES;
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyHtoD_v2(dst: u64, src: *const u8, len: usize) -> i32 {
    with_context(|_, state| match bytes(state, dst, len) {
        Some(data) => {
            data.copy_from_slice(std::slice::from_raw_parts(src, len));
            0
        }
        None => INVALID_VALUE,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuMemcpyDtoH_v2(dst: *mut u8, src: u64, len: usize) -> i32 {
    with_context(|_, state| match bytes(state, src, len) {
        Some(data) => {
            std::slice::from_raw_parts_mut(dst, len).copy_from_slice(data);
            0
        }
        None => INVALID_VALUE,
    })
}

#[no_mangle]
pub extern "C" fn cuMemcpyDtoD_v2(dst: u64, src: u64, len: usize) -> i32 {
    with_context(|_, state| {
        let Some(data) = bytes(state, src, len).map(|data| data.to_vec()) else {
            return INVALID_VALUE;
        };
        match bytes(state, dst, len) {
            Some(target) => {
                target.copy_from_slice(&data);
                0
            }
            None => INVALID_VALUE,
        }
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD8_v2(dst: u64, value: u8, count: usize) -> i32 {
    with_context(|_, state| match bytes(state, dst, count) {
        Some(data) => {
            data.fill(value);
            0
        }
        None => INVALID_VALUE,
    })
}

#[no_mangle]
pub extern "C" fn cuMemsetD32_v2(dst: u64, value: u32, count: usize) -> i32 {
    with_context(|_, state| match bytes(state, dst, count * 4) {
        Some(data) => {
            for word in data.chunks_exact_mut(4) {
                word.copy_from_slice(&value.to_ne_bytes());
            }
            0
        }
        None => INVALID_VALUE,
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleLoadData(module: *mut usize, image: *const c_char) -> i32 {
    let text = CStr::from_ptr(image).to_bytes();
    with_context(|_, _| {
        if !text.starts_with(b".version") {
            return INVALID_VALUE;
        }
        *module = 7;
        0
    })
}

#[no_mangle]
pub extern "C" fn cuModuleUnload(module: usize) -> i32 {
    with_context(|_, _| if module == 7 { 0 } else { INVALID_VALUE })
}

#[no_mangle]
pub unsafe extern "C" fn cuModuleGetFunction(
    function: *mut usize,
    module: usize,
    name: *const c_char,
) -> i32 {
    let name = CStr::from_ptr(name).to_bytes();
    with_context(|_, _| {
        if module != 7 {
            return INVALID_VALUE;
        }
        *function = match name {
            b"vec_add" => VEC_ADD,
            b"greedy" => GREEDY,
            _ => return NOT_FOUND,
        };
        0
    })
}

#[no_mangle]
pub unsafe extern "C" fn cuLaunchKernel(
    function: usize,
    grid_x: u32,
    grid_y: u32,
    grid_z: u32,
    block_x: u32,
    block_y: u32,
    block_z: u32,
    _shared_mem_bytes: u32,
    _stream: *mut c_void,
    params: *const *const c_void,
    _extra: *mut *mut c_void,
) -> i32 {
    with_context(|_, state| match function {
        VEC_ADD => {
            let pointer = |index: usize| **params.add(index).cast::<*const u64>();
            let count = **params.add(3).cast::<*const u32>() as usize;
            let threads = [grid_x, grid_y, grid_z, block_x, block_y, block_z]
                .iter()
                .product::<u32>() as usize;
            let len = count.min(threads) * 4;
            let (Some(a), Some(b)) = (
                bytes(state, pointer(0), len).map(|data| data.to_vec()),
                bytes(state, pointer(1), len).map(|data| data.to_vec()),
            ) else {
                return INVALID_VALUE;
            };
            let Some(out) = bytes(state, pointer(2), len) else {
                return INVALID_VALUE;
            };
            let float = |word: &[u8]| f32::from_ne_bytes([word[0], word[1], word[2], word[3]]);
            for ((out, a), b) in out
                .chunks_exact_mut(4)
                .zip(a.chunks_exact(4))
                .zip(b.chunks_exact(4))
            {
                out.copy_from_slice(&(float(a) + float(b)).to_ne_bytes());
            }
            0
        }
        // Declares the most and the largest parameters that CUDA allows, and reads all of them.
        GREEDY => {
            const MAX_BYTES: usize = 32_764;
            let first = **params.cast::<*const u32>();
            for index in 1..MAX_BYTES {
                let slot = *params.add(index).cast::<*const u8>();
                if slot.read() != 0 || slot.add(MAX_BYTES - 1).read() != 0 {
                    return INVALID_VALUE;
                }
            }
            if first == 5 {
                0
            } else {
                INVALID_VALUE
            }
        }
        _ => INVALID_VALUE,
    })
}
