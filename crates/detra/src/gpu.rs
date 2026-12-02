//! Matrix products and the recurrence of gated delta layers on the GPU (Metal, macOS
//! only).
//!
//! The kernels compute exactly what the CPU code computes, with integer operations
//! only. A matrix product is a wrapping `i64` sum of `i32` products per output, and the
//! recurrence sums `i128` products the same way. Wrapping addition is associative and
//! commutative, so the order in which the GPU adds cannot change a single bit. Every
//! other step (rounding shifts, truncation, wrapping) is the same integer operation as
//! on the CPU. The nonlinear functions stay on the CPU.
//!
//! The weights are not copied: on Apple silicon the GPU reads them from the same
//! memory as the CPU. Metal is called through the Objective-C runtime directly, so the
//! crate keeps having no dependencies. Without a usable GPU everything runs on the CPU,
//! with the same results.

use crate::model::{Model, Tensor};
use crate::pool::Weight;

#[cfg(target_os = "macos")]
pub use metal::Gpu;

/// Stand-in on platforms without Metal: never available.
#[cfg(not(target_os = "macos"))]
pub struct Gpu(());

#[cfg(not(target_os = "macos"))]
impl Gpu {
    pub fn new(_model: &std::sync::Arc<Model>) -> Option<Gpu> {
        None
    }

    pub fn matmul(&mut self, _jobs: &[(Weight, u32)], _x: &[i32], _count: usize) -> Option<Vec<Vec<i64>>> {
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn delta(
        &mut self,
        _dims: (usize, usize, usize, usize),
        _count: usize,
        _mem: &mut [i64],
        _key: &[i64],
        _query: &[i64],
        _gates: &[[i64; 2]],
        _value: &[i32],
    ) -> Option<Vec<i64>> {
        None
    }
}

/// Elements and encoding of the matrix `weight` selects.
fn data(model: &Model, weight: Weight) -> (*const u8, usize, bool) {
    match weight.get(model) {
        Tensor::Wide(v) => (v.as_ptr().cast(), v.len() * 4, false),
        Tensor::Packed(v) => (v.as_ptr().cast(), v.len() * 2, true),
    }
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod metal {
    use super::data;
    use crate::model::Model;
    use crate::pool::Weight;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_int, c_void, CStr};
    use std::sync::{Arc, OnceLock};

    type Id = *mut c_void;
    type Sel = *const c_void;

    #[link(name = "objc")]
    extern "C" {
        fn sel_registerName(name: *const c_char) -> Sel;
        fn objc_getClass(name: *const c_char) -> Id;
        fn objc_msgSend();
        fn objc_autoreleasePoolPush() -> *mut c_void;
        fn objc_autoreleasePoolPop(pool: *mut c_void);
    }

    #[link(name = "Metal", kind = "framework")]
    extern "C" {
        fn MTLCreateSystemDefaultDevice() -> Id;
    }

    #[link(name = "Foundation", kind = "framework")]
    extern "C" {}

    extern "C" {
        fn getpagesize() -> c_int;
    }

    /// `[obj sel:args...]`. `objc_msgSend` must be called through a pointer of the
    /// method's exact type.
    macro_rules! msg {
        ($obj:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; $ret:ty) => {{
            let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
                std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            f($obj, sel_registerName(concat!($sel, "\0").as_ptr().cast()) $(, $arg)*)
        }};
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Size {
        width: usize,
        height: usize,
        depth: usize,
    }

    /// `MTLResourceStorageModeShared`: memory the CPU and the GPU both access.
    const SHARED: usize = 0;
    /// `MTLCommandBufferStatusCompleted`.
    const COMPLETED: usize = 4;

    /// Rows per threadgroup of the matrix-vector kernels (one SIMD group per row).
    const GEMV_ROWS: usize = 8;
    /// Output tile of the matrix-matrix kernels: rows by input vectors (`TM * 16` and
    /// `TN * 16` in the kernel source).
    const TILE: (usize, usize) = (64, 64);
    /// Above this many input vectors the tiled matrix-matrix kernel is used.
    const GEMV_MAX: usize = 4;

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct Params {
    uint rows;
    uint cols;
    uint count;
    uint offset;
    uint shift;
};

// rshift_round: (sum + 2^(shift-1)) >> shift, wrapping, arithmetic shift.
inline long finish(ulong sum, constant Params &p) {
    return as_type<long>(sum + (1ul << (p.shift - 1))) >> p.shift;
}

// The value a packed weight stands for: an 11-bit mantissa times a power of two.
inline int unpack(short p) {
    return int(uint(int(p) >> 5) << uint(int(p) & 31));
}

inline int load(const device short *w, ulong i) { return unpack(w[i]); }
inline int load(const device int *w, ulong i) { return w[i]; }

// acc + a * b, wrapping. The product itself always fits in 63 bits.
inline ulong mac(ulong acc, int a, int b) { return acc + ulong(long(a) * long(b)); }

inline ulong shuffle_xor(ulong v, ushort d) {
    uint2 u = as_type<uint2>(v);
    return as_type<ulong>(uint2(simd_shuffle_xor(u.x, d), simd_shuffle_xor(u.y, d)));
}

// One SIMD group per weight row; each lane handles every 32nd column. Used for few
// input vectors (at most 4), where reading the weights is what takes time.
template <typename W>
inline void gemv(const device W *w, const device int *x, device long *out, constant Params &p,
                 uint row, uint lane) {
    if (row >= p.rows) return;
    const device W *wr = w + p.offset + ulong(row) * p.cols;
    ulong acc[4] = {0, 0, 0, 0};
    for (uint c = lane; c < p.cols; c += 32) {
        int a = load(wr, c);
        for (uint t = 0; t < 4; t++) {
            if (t < p.count) acc[t] = mac(acc[t], a, x[ulong(t) * p.cols + c]);
        }
    }
    for (uint t = 0; t < p.count && t < 4; t++) {
        ulong v = acc[t];
        for (ushort d = 16; d > 0; d >>= 1) v += shuffle_xor(v, d);
        if (lane == 0) out[ulong(t) * p.rows + row] = finish(v, p);
    }
}

kernel void gemv_packed(const device short *w [[buffer(0)]], const device int *x [[buffer(1)]],
                        device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    gemv(w, x, out, p, group * 8 + simd, lane);
}

kernel void gemv_wide(const device int *w [[buffer(0)]], const device int *x [[buffer(1)]],
                      device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    gemv(w, x, out, p, group * 8 + simd, lane);
}

// A tile of TM * 16 rows by TN * 16 input vectors per threadgroup of 256 threads, each
// computing TM x TN outputs. Columns are processed in chunks of KC staged in
// threadgroup memory; out-of-range elements are read as 0, which adds nothing.
#define TM 4
#define TN 4
#define KC 32
#define BM (TM * 16)
#define BN (TN * 16)

template <typename W>
inline void gemm(const device W *w, const device int *x, device long *out, constant Params &p,
                 uint2 group, uint tid, threadgroup int (*ws)[BM + 1], threadgroup int (*xs)[BN + 1]) {
    const uint row0 = group.x * BM, t0 = group.y * BN;
    const uint tr = tid % 16, tt = tid / 16;
    ulong acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) acc[i][j] = 0;
    for (uint c0 = 0; c0 < p.cols; c0 += KC) {
        for (uint e = tid; e < BM * KC; e += 256) {
            uint r = e / KC, c = e % KC, col = c0 + c, row = row0 + r;
            ws[c][r] = (row < p.rows && col < p.cols) ? load(w + p.offset, ulong(row) * p.cols + col) : 0;
        }
        for (uint e = tid; e < BN * KC; e += 256) {
            uint r = e / KC, c = e % KC, col = c0 + c, t = t0 + r;
            xs[c][r] = (t < p.count && col < p.cols) ? x[ulong(t) * p.cols + col] : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0; c < KC; c++) {
            int a[TM], b[TN];
            for (uint i = 0; i < TM; i++) a[i] = ws[c][tr + 16 * i];
            for (uint j = 0; j < TN; j++) b[j] = xs[c][tt + 16 * j];
            for (uint i = 0; i < TM; i++)
                for (uint j = 0; j < TN; j++) acc[i][j] = mac(acc[i][j], a[i], b[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < TM; i++) {
        uint row = row0 + tr + 16 * i;
        for (uint j = 0; j < TN; j++) {
            uint t = t0 + tt + 16 * j;
            if (row < p.rows && t < p.count) out[ulong(t) * p.rows + row] = finish(acc[i][j], p);
        }
    }
}

kernel void gemm_packed(const device short *w [[buffer(0)]], const device int *x [[buffer(1)]],
                        device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ws[KC][BM + 1], xs[KC][BN + 1];
    gemm(w, x, out, p, group, tid, ws, xs);
}

kernel void gemm_wide(const device int *w [[buffer(0)]], const device int *x [[buffer(1)]],
                      device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ws[KC][BM + 1], xs[KC][BN + 1];
    gemm(w, x, out, p, group, tid, ws, xs);
}

// 128-bit integers, wrapping, as two 64-bit words.
struct wide { ulong lo; ulong hi; };

inline wide mul_wide(long a, long b) { return wide{ulong(a) * ulong(b), ulong(mulhi(a, b))}; }

inline wide add_wide(wide a, wide b) {
    ulong lo = a.lo + b.lo;
    return wide{lo, a.hi + b.hi + ulong(lo < b.lo)};
}

// rshift_round_wide(a, 30): (a + 2^29) >> 30, truncated to 64 bits.
inline long round30(wide a) {
    wide r = add_wide(a, wide{1ul << 29, 0});
    return long((r.lo >> 30) | (r.hi << 34));
}

// Sum over the SIMD group.
inline wide simd_total(wide a) {
    for (ushort d = 16; d > 0; d >>= 1) a = add_wide(a, wide{shuffle_xor(a.lo, d), shuffle_xor(a.hi, d)});
    return a;
}

struct DeltaParams {
    uint count;
    uint heads;
    uint k_heads;
    uint kd;
    uint vd;
};

// Recurrent memory of gated delta layers. Column j of value head h evolves on its own
// over all positions; one SIMD group handles one column, each lane every 32nd row.
// mem: [heads][kd][vd]; key, query: [count][k_heads][kd]; gates: [count][heads] pairs
// (decay, beta); value: [count][heads][vd]; core: [count][heads][vd].
kernel void delta(device long *mem [[buffer(0)]], const device long *key [[buffer(1)]],
                  const device long *query [[buffer(2)]], const device long2 *gates [[buffer(3)]],
                  const device int *value [[buffer(4)]], device long *core [[buffer(5)]],
                  constant DeltaParams &p [[buffer(6)]],
                  uint group [[threadgroup_position_in_grid]],
                  uint simd [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint column = group * 4 + simd;
    if (column >= p.heads * p.vd) return;
    const uint h = column / p.vd, j = column % p.vd, kh = h / (p.heads / p.k_heads);
    device long *m = mem + ulong(h) * p.kd * p.vd + j;
    long s[8];
    for (uint r = 0; r < 8; r++) {
        uint i = lane + 32 * r;
        s[r] = i < p.kd ? m[ulong(i) * p.vd] : 0;
    }
    for (uint t = 0; t < p.count; t++) {
        const device long *k = key + (ulong(t) * p.k_heads + kh) * p.kd;
        const device long *q = query + (ulong(t) * p.k_heads + kh) * p.kd;
        const long2 g = gates[ulong(t) * p.heads + h];
        const ulong at = (ulong(t) * p.heads + h) * p.vd + j;
        // Decay the memory and read what it stores under the key.
        wide acc = wide{0, 0};
        for (uint r = 0; r < 8; r++) {
            uint i = lane + 32 * r;
            if (i < p.kd) {
                s[r] = round30(mul_wide(s[r], g.x));
                acc = add_wide(acc, mul_wide(s[r], k[i]));
            }
        }
        acc = simd_total(acc);
        // Move the stored value toward the new one, then read with the query.
        long error = long((ulong(long(value[at])) << 12) - ulong(round30(acc)));
        long dv = round30(mul_wide(error, g.y));
        wide read = wide{0, 0};
        for (uint r = 0; r < 8; r++) {
            uint i = lane + 32 * r;
            if (i < p.kd) {
                s[r] = long(ulong(s[r]) + ulong(round30(mul_wide(k[i], dv))));
                read = add_wide(read, mul_wide(s[r], q[i]));
            }
        }
        read = simd_total(read);
        if (lane == 0) core[at] = round30(read);
    }
    for (uint r = 0; r < 8; r++) {
        uint i = lane + 32 * r;
        if (i < p.kd) m[ulong(i) * p.vd] = s[r];
    }
}
"#;

    /// Largest `lin_k_dim` the delta kernel handles (8 rows per lane).
    const DELTA_MAX_KD: usize = 256;
    /// Columns per threadgroup of the delta kernel (one SIMD group per column).
    const DELTA_COLUMNS: usize = 4;

    #[repr(C)]
    struct DeltaParams {
        count: u32,
        heads: u32,
        k_heads: u32,
        kd: u32,
        vd: u32,
    }

    #[repr(C)]
    struct Params {
        rows: u32,
        cols: u32,
        count: u32,
        offset: u32,
        shift: u32,
    }

    /// The device, its queue and the compiled kernels, shared by all sessions.
    struct Device {
        device: Id,
        queue: Id,
        /// `gemv_packed`, `gemv_wide`, `gemm_packed`, `gemm_wide`, `delta`.
        pipelines: [Id; 5],
    }

    // Metal devices, queues and pipeline states may be used from any thread.
    unsafe impl Send for Device {}
    unsafe impl Sync for Device {}

    /// Release an Objective-C object.
    unsafe fn release(obj: Id) {
        if !obj.is_null() {
            msg!(obj, "release"; ());
        }
    }

    /// Text of an `NSError`.
    unsafe fn describe(error: Id) -> String {
        if error.is_null() {
            return "unknown error".into();
        }
        let text: Id = msg!(error, "localizedDescription"; Id);
        let utf8: *const c_char = msg!(text, "UTF8String"; *const c_char);
        if utf8.is_null() {
            return "unknown error".into();
        }
        CStr::from_ptr(utf8).to_string_lossy().into_owned()
    }

    impl Device {
        /// The system's default GPU, or `None` if it has none or a kernel fails to
        /// compile (then everything runs on the CPU, with the same results).
        fn get() -> Option<&'static Device> {
            static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
            DEVICE
                .get_or_init(|| unsafe {
                    let pool = objc_autoreleasePoolPush();
                    // A machine without a Metal device is normal; anything else is a bug.
                    let device = MTLCreateSystemDefaultDevice();
                    let device = (!device.is_null()).then(|| Device::create(device));
                    objc_autoreleasePoolPop(pool);
                    device?.map_err(|e| eprintln!("GPU not used: {e}")).ok()
                })
                .as_ref()
        }

        unsafe fn create(device: Id) -> Result<Device, String> {
            let class = objc_getClass(c"NSString".as_ptr());
            let source = std::ffi::CString::new(SOURCE).map_err(|e| e.to_string())?;
            let source: Id = msg!(class, "stringWithUTF8String:", source.as_ptr() => *const c_char; Id);
            let mut error: Id = std::ptr::null_mut();
            let library: Id = msg!(device, "newLibraryWithSource:options:error:",
                source => Id, std::ptr::null_mut() => Id, &mut error => *mut Id; Id);
            if library.is_null() {
                return Err(format!("the kernels do not compile: {}", describe(error)));
            }
            let mut pipelines = [std::ptr::null_mut(); 5];
            let names = [c"gemv_packed", c"gemv_wide", c"gemm_packed", c"gemm_wide", c"delta"];
            let threads = [GEMV_ROWS * 32, GEMV_ROWS * 32, 256, 256, DELTA_COLUMNS * 32];
            for ((slot, name), threads) in pipelines.iter_mut().zip(names).zip(threads) {
                let name: Id = msg!(class, "stringWithUTF8String:", name.as_ptr() => *const c_char; Id);
                let function: Id = msg!(library, "newFunctionWithName:", name => Id; Id);
                if function.is_null() {
                    return Err("a kernel is missing".into());
                }
                let mut error: Id = std::ptr::null_mut();
                *slot = msg!(device, "newComputePipelineStateWithFunction:error:",
                    function => Id, &mut error => *mut Id; Id);
                release(function);
                if slot.is_null() {
                    return Err(format!("a kernel does not load: {}", describe(error)));
                }
                let limit: usize = msg!(*slot, "maxTotalThreadsPerThreadgroup"; usize);
                if limit < threads {
                    return Err(format!("a kernel allows only {limit} threads per threadgroup"));
                }
            }
            release(library);
            let queue: Id = msg!(device, "newCommandQueue"; Id);
            if queue.is_null() {
                return Err("no command queue".into());
            }
            Ok(Device { device, queue, pipelines })
        }

        /// A new shared buffer of at least `len` bytes.
        unsafe fn buffer(&self, len: usize) -> Option<Id> {
            let buffer: Id = msg!(self.device, "newBufferWithLength:options:", len.max(16) => usize, SHARED => usize; Id);
            (!buffer.is_null()).then_some(buffer)
        }
    }

    /// A weight matrix as the GPU sees it.
    struct Matrix {
        buffer: Id,
        /// Index of the first element in the buffer.
        offset: u32,
        packed: bool,
    }

    /// GPU state of one session: views of the model's weights and scratch buffers.
    pub struct Gpu {
        device: &'static Device,
        /// Keeps the memory the weight buffers point into alive.
        model: Arc<Model>,
        matrices: HashMap<Weight, Matrix>,
        /// Buffers reused from call to call, with their sizes.
        scratch: Vec<(Id, usize)>,
    }

    // The buffers are only used by the thread that currently owns the session.
    unsafe impl Send for Gpu {}

    impl Gpu {
        /// `None` if there is no usable GPU.
        pub fn new(model: &Arc<Model>) -> Option<Gpu> {
            let device = Device::get()?;
            Some(Gpu {
                device,
                model: Arc::clone(model),
                matrices: HashMap::new(),
                scratch: Vec::new(),
            })
        }

        /// A buffer that shows the GPU the matrix in place, without copying it. Metal
        /// needs page-aligned memory, so the buffer covers the whole pages the matrix
        /// lies in and the matrix starts at an offset within it.
        unsafe fn matrix(&mut self, weight: Weight) -> Option<&Matrix> {
            if !self.matrices.contains_key(&weight) {
                let (ptr, len, packed) = data(&self.model, weight);
                let page = getpagesize() as usize;
                let start = ptr as usize / page * page;
                let end = (ptr as usize + len).div_ceil(page) * page;
                let element = if packed { 2 } else { 4 };
                let offset = u32::try_from((ptr as usize - start) / element).ok()?;
                let buffer: Id = msg!(self.device.device, "newBufferWithBytesNoCopy:length:options:deallocator:",
                    start as *mut c_void => *mut c_void, end - start => usize, SHARED => usize,
                    std::ptr::null_mut() => Id; Id);
                if buffer.is_null() {
                    return None;
                }
                self.matrices.insert(weight, Matrix { buffer, offset, packed });
            }
            self.matrices.get(&weight)
        }

        /// Scratch buffer `i`, of at least `len` bytes. Its contents are not kept.
        unsafe fn scratch(&mut self, i: usize, len: usize) -> Option<Id> {
            if self.scratch.len() <= i {
                self.scratch.resize(i + 1, (std::ptr::null_mut(), 0));
            }
            let slot = &mut self.scratch[i];
            if slot.1 < len {
                release(slot.0);
                *slot = (std::ptr::null_mut(), 0);
                let len = len.next_power_of_two();
                *slot = (self.device.buffer(len)?, len);
            }
            Some(slot.0)
        }

        /// Scratch buffer `i` holding a copy of `values`.
        unsafe fn upload<T: Copy>(&mut self, i: usize, values: &[T]) -> Option<Id> {
            let buffer = self.scratch(i, size_of_val(values))?;
            let contents: *mut T = msg!(buffer, "contents"; *mut c_void).cast();
            std::ptr::copy_nonoverlapping(values.as_ptr(), contents, values.len());
            Some(buffer)
        }

        /// The first `len` values in scratch buffer `i`.
        unsafe fn download<T: Copy>(&self, i: usize, len: usize) -> &[T] {
            let contents: *const T = msg!(self.scratch[i].0, "contents"; *mut c_void).cast();
            std::slice::from_raw_parts(contents, len)
        }

        /// Encode work with `encode`, run it and wait until it is done.
        unsafe fn submit(&self, encode: impl FnOnce(Id) -> Option<()>) -> Option<()> {
            let commands: Id = msg!(self.device.queue, "commandBuffer"; Id);
            if commands.is_null() {
                return None;
            }
            let encoder: Id = msg!(commands, "computeCommandEncoder"; Id);
            if encoder.is_null() {
                return None;
            }
            let encoded = encode(encoder);
            msg!(encoder, "endEncoding"; ());
            encoded?;
            msg!(commands, "commit"; ());
            msg!(commands, "waitUntilCompleted"; ());
            let status: usize = msg!(commands, "status"; usize);
            if status != COMPLETED {
                let error: Id = msg!(commands, "error"; Id);
                eprintln!("GPU error, using the CPU: {}", describe(error));
                return None;
            }
            Some(())
        }

        /// `[encoder setBytes:value length:size atIndex:index]`.
        unsafe fn set_bytes<T>(encoder: Id, value: &T, index: usize) {
            msg!(encoder, "setBytes:length:atIndex:", (value as *const T).cast::<c_void>() => *const c_void,
                size_of::<T>() => usize, index => usize; ());
        }

        unsafe fn set_buffer(encoder: Id, buffer: Id, offset: usize, index: usize) {
            msg!(encoder, "setBuffer:offset:atIndex:", buffer => Id, offset => usize, index => usize; ());
        }

        unsafe fn dispatch(encoder: Id, pipeline: Id, groups: (usize, usize), threads: usize) {
            let groups = Size { width: groups.0, height: groups.1, depth: 1 };
            let threads = Size { width: threads, height: 1, depth: 1 };
            msg!(encoder, "setComputePipelineState:", pipeline => Id; ());
            msg!(encoder, "dispatchThreadgroups:threadsPerThreadgroup:", groups => Size, threads => Size; ());
        }

        /// Products of the matrices in `jobs` with the `count` input vectors in `x`, all
        /// of the same width, as `Pool::matmul` computes them: per matrix `count`
        /// vectors of wrapping row sums, each shifted right by the matrix's shift
        /// (rounded). `None` if the GPU fails (the caller then uses the CPU).
        pub fn matmul(&mut self, jobs: &[(Weight, u32)], x: &[i32], count: usize) -> Option<Vec<Vec<i64>>> {
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let result = self.run(jobs, x, count);
                objc_autoreleasePoolPop(pool);
                result
            }
        }

        unsafe fn run(&mut self, jobs: &[(Weight, u32)], x: &[i32], count: usize) -> Option<Vec<Vec<i64>>> {
            let cols = x.len() / count;
            let rows: Vec<usize> = jobs.iter().map(|&(w, _)| w.get(&self.model).len() / cols).collect();
            let total: usize = rows.iter().map(|r| r * count).sum();
            let input = self.upload(0, x)?;
            let output = self.scratch(1, total * 8)?;
            let mut work = Vec::new();
            for (&(weight, shift), &n_rows) in jobs.iter().zip(&rows) {
                if !(1..64).contains(&shift) {
                    return None;
                }
                let matrix = self.matrix(weight)?;
                let params = Params {
                    rows: u32::try_from(n_rows).ok()?,
                    cols: u32::try_from(cols).ok()?,
                    count: u32::try_from(count).ok()?,
                    offset: matrix.offset,
                    shift,
                };
                work.push((matrix.buffer, matrix.packed, params));
            }
            let pipelines = &self.device.pipelines;
            self.submit(|encoder| {
                let mut start = 0;
                for (buffer, packed, params) in &work {
                    let n_rows = params.rows as usize;
                    Gpu::set_buffer(encoder, *buffer, 0, 0);
                    Gpu::set_buffer(encoder, input, 0, 1);
                    Gpu::set_buffer(encoder, output, start * 8, 2);
                    Gpu::set_bytes(encoder, params, 3);
                    let gemm = count > GEMV_MAX;
                    let pipeline = pipelines[usize::from(gemm) * 2 + usize::from(!packed)];
                    if gemm {
                        Gpu::dispatch(encoder, pipeline, (n_rows.div_ceil(TILE.0), count.div_ceil(TILE.1)), 256);
                    } else {
                        Gpu::dispatch(encoder, pipeline, (n_rows.div_ceil(GEMV_ROWS), 1), GEMV_ROWS * 32);
                    }
                    start += n_rows * count;
                }
                Some(())
            })?;
            let values: &[i64] = self.download(1, total);
            let mut out = Vec::with_capacity(jobs.len());
            let mut start = 0;
            for n_rows in rows {
                out.push(values[start..start + n_rows * count].to_vec());
                start += n_rows * count;
            }
            Some(out)
        }

        /// The recurrent memory of a gated delta layer over `count` positions, as in
        /// `engine::delta_head`. `mem` holds the memory of all value heads and is
        /// updated in place. `key` and `query` are per position and key head,
        /// `gates` the `(decay, beta)` pairs and `value` the values per position and
        /// value head. Returns what each value head reads, per position, or `None`
        /// if the GPU cannot do it (`mem` is then unchanged).
        #[allow(clippy::too_many_arguments)]
        pub fn delta(
            &mut self,
            dims: (usize, usize, usize, usize),
            count: usize,
            mem: &mut [i64],
            key: &[i64],
            query: &[i64],
            gates: &[[i64; 2]],
            value: &[i32],
        ) -> Option<Vec<i64>> {
            let (heads, k_heads, kd, vd) = dims;
            // The kernel numbers the columns of all heads with 32 bits.
            if kd > DELTA_MAX_KD || u32::try_from(heads * vd).is_err() {
                return None;
            }
            let params = DeltaParams {
                count: u32::try_from(count).ok()?,
                heads: u32::try_from(heads).ok()?,
                k_heads: u32::try_from(k_heads).ok()?,
                kd: u32::try_from(kd).ok()?,
                vd: u32::try_from(vd).ok()?,
            };
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let result = (|| {
                    let buffers = [
                        self.upload(0, mem)?,
                        self.upload(1, key)?,
                        self.upload(2, query)?,
                        self.upload(3, gates)?,
                        self.upload(4, value)?,
                        self.scratch(5, count * heads * vd * 8)?,
                    ];
                    let pipeline = self.device.pipelines[4];
                    self.submit(|encoder| {
                        for (i, &buffer) in buffers.iter().enumerate() {
                            Gpu::set_buffer(encoder, buffer, 0, i);
                        }
                        Gpu::set_bytes(encoder, &params, 6);
                        Gpu::dispatch(encoder, pipeline, ((heads * vd).div_ceil(DELTA_COLUMNS), 1), DELTA_COLUMNS * 32);
                        Some(())
                    })?;
                    mem.copy_from_slice(self.download(0, mem.len()));
                    Some(self.download::<i64>(5, count * heads * vd).to_vec())
                })();
                objc_autoreleasePoolPop(pool);
                result
            }
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            unsafe {
                for matrix in self.matrices.values() {
                    release(matrix.buffer);
                }
                for &(buffer, _) in &self.scratch {
                    release(buffer);
                }
            }
        }
    }
}
