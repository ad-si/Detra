//! The forward pass on the GPU (Metal, macOS only).
//!
//! Every kernel computes exactly what the reference code in `engine` computes, with
//! integer operations only: 128-bit products, sums, shifts, divisions and square roots
//! are emulated with 64-bit words where the CPU code uses `i128`/`u128`, and the
//! fixed-point series of `fixed` are evaluated with the same operations in the same
//! order. Sums the GPU splits between threads are wrapping integer sums, which are
//! associative and commutative, so the order in which the GPU adds cannot change a
//! single bit.
//!
//! A call encodes the whole forward pass for its positions and waits once, so that a
//! generated token costs one round trip to the GPU. The state of every layer (the
//! key/value caches, the convolution inputs and the recurrent memory of gated delta
//! layers) stays on the GPU between calls. The state that a call replaces is kept in
//! a second buffer until the call has succeeded, so a failed call leaves the state
//! as it was and the session can continue on the CPU with the same results.
//!
//! The weights are not copied: on Apple silicon the GPU reads them from the same
//! memory as the CPU. Metal is called through the Objective-C runtime directly, so the
//! crate keeps having no dependencies. Without a usable GPU everything runs on the CPU,
//! with the same results.

#[cfg(not(target_os = "macos"))]
use crate::engine::LayerState;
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

    pub fn usable(_model: &Model) -> bool {
        false
    }

    pub fn matmul(&mut self, _jobs: &[(Weight, u32)], _x: &[i32], _count: usize) -> Option<Vec<Vec<i64>>> {
        None
    }

    pub(crate) fn load(&mut self, _states: &[LayerState], _pos: usize) -> Option<()> {
        None
    }

    pub(crate) fn save(&self, _states: &mut [LayerState], _pos: usize) {}

    pub(crate) fn forward(&mut self, _tokens: &[u32], _pos: usize, _want_logits: bool) -> Option<(Vec<i32>, Vec<i32>)> {
        None
    }
}

/// Address and size in bytes of the parts of a matrix in memory: its elements, or the
/// planes and exception lists of a compact matrix.
fn parts(tensor: &Tensor) -> Vec<(*const u8, usize)> {
    fn part<T>(v: &[T]) -> (*const u8, usize) {
        (v.as_ptr().cast(), size_of_val(v))
    }
    match tensor {
        Tensor::Wide(v) => vec![part(v)],
        Tensor::Packed(v) => vec![part(v)],
        Tensor::Compact(c) => vec![
            part(&c.mantissas),
            part(&c.exponents),
            part(&c.bases),
            part(&c.row_start),
            part(&c.columns),
            part(&c.values),
        ],
    }
}

/// Every matrix of a model, the token embeddings first.
fn matrices(model: &Model) -> Vec<&Tensor> {
    let mut all = vec![&model.tok_emb, model.classifier()];
    for (l, layer) in model.layers.iter().enumerate() {
        let weights: &[fn(usize) -> Weight] = match layer.mixer {
            crate::model::Mixer::Attention(_) => &[Weight::Wq, Weight::Wk, Weight::Wv, Weight::Wo],
            crate::model::Mixer::Delta(_) => &[Weight::Qkv, Weight::Z, Weight::B, Weight::A, Weight::Out],
        };
        all.extend(weights.iter().map(|w| w(l).get(model)));
        all.extend([Weight::Gate(l), Weight::Up(l), Weight::Down(l)].map(|w| w.get(model)));
    }
    all
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
mod metal {
    use super::{matrices, parts};
    use crate::engine::LayerState;
    use crate::fixed::isqrt_u128;
    use crate::model::{Mixer, Model, Tensor};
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
    /// method's exact type. Each call site looks its selector up once.
    macro_rules! msg {
        ($obj:expr, $sel:literal $(, $arg:expr => $ty:ty)* ; $ret:ty) => {{
            use std::sync::atomic::{AtomicPtr, Ordering};
            static SEL: AtomicPtr<c_void> = AtomicPtr::new(std::ptr::null_mut());
            let mut sel = SEL.load(Ordering::Relaxed);
            if sel.is_null() {
                sel = sel_registerName(concat!($sel, "\0").as_ptr().cast()).cast_mut();
                SEL.store(sel, Ordering::Relaxed);
            }
            let f: unsafe extern "C" fn(Id, Sel $(, $ty)*) -> $ret =
                std::mem::transmute(objc_msgSend as unsafe extern "C" fn());
            f($obj, sel.cast_const() $(, $arg)*)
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
    /// `MTLDispatchTypeConcurrent`.
    const CONCURRENT: usize = 1;
    /// `MTLBarrierScopeBuffers`.
    const BARRIER_BUFFERS: usize = 1;

    /// Rows per threadgroup of the matrix-vector kernels (one SIMD group per row).
    const GEMV_ROWS: usize = 8;
    /// Output tile of the matrix-matrix kernels: rows by input vectors (`TM * 16` and
    /// `TN * 16` in the kernel source).
    const TILE: (usize, usize) = (64, 64);
    /// Rows per SIMD group of the kernel for one input vector.
    const GEMV1_ROWS: usize = 1;
    /// SIMD groups per threadgroup of that kernel.
    const GEMV1_SIMDS: usize = 8;
    /// Above this many input vectors the tiled matrix-matrix kernel is used.
    const GEMV_MAX: usize = 4;
    /// Threads per threadgroup of the other kernels (8 SIMD groups).
    const GROUP: usize = 256;
    /// Largest `lin_k_dim` the delta kernel handles (8 rows per lane).
    const DELTA_MAX_KD: usize = 256;
    /// Columns per threadgroup of the delta kernel (one SIMD group per column).
    const DELTA_COLUMNS: usize = 4;
    /// Bytes of attention scores one dispatch may use; longer runs are split.
    const SCORES_MAX: usize = 32 << 20;
    /// From this many positions on, every layer gets a command buffer of its own, so
    /// that no single one runs for long.
    const SPLIT_MIN: usize = 16;

    const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------------
// 64-bit integers. Arithmetic that may wrap is done on ulong.

constant long LMIN = -0x7fffffffffffffffl - 1;
constant long LMAX = 0x7fffffffffffffffl;

inline long add64(long a, long b) { return as_type<long>(as_type<ulong>(a) + as_type<ulong>(b)); }
inline long shl64(long a, uint s) { return as_type<long>(as_type<ulong>(a) << s); }
// rshift_round: (a + 2^(s-1)) >> s, wrapping.
inline long rshift_round(long a, uint s) { return add64(a, 1l << (s - 1)) >> s; }
inline long max64(long a, long b) { return a > b ? a : b; }
inline int sat32(long v) { return int(v < -2147483648l ? -2147483648l : (v > 2147483647l ? 2147483647l : v)); }
// `as i32`: the low 32 bits.
inline int trunc32(long v) { return as_type<int>(uint(as_type<ulong>(v))); }
inline long sat_add(long a, long b) {
    long r = add64(a, b);
    return ((a < 0) == (b < 0) && (r < 0) != (a < 0)) ? (a < 0 ? LMIN : LMAX) : r;
}
inline long sat_sub(long a, long b) {
    long r = as_type<long>(as_type<ulong>(a) - as_type<ulong>(b));
    return ((a < 0) != (b < 0) && (r < 0) != (a < 0)) ? (a < 0 ? LMIN : LMAX) : r;
}
inline long sat_abs(long a) { return a == LMIN ? LMAX : (a < 0 ? -a : a); }

inline ulong shuffle_xor(ulong v, ushort d) {
    uint2 u = as_type<uint2>(v);
    return as_type<ulong>(uint2(simd_shuffle_xor(u.x, d), simd_shuffle_xor(u.y, d)));
}

// Integer division by a variable is slow on the GPU for 64-bit operands, so divisions
// are done by 32-bit digits where they can be.

// (u1 * 2^32 + u0) / v for u1 < v (so the quotient fits in 32 bits), with 32-bit
// operations only (Hacker's Delight, divlu).
inline uint divlu(uint u1, uint u0, uint v) {
    const uint b = 65536;
    uint s = clz(v);
    v <<= s;
    uint vn1 = v >> 16, vn0 = v & 0xffff;
    uint un32 = (u1 << s) | (s == 0 ? 0 : u0 >> (32 - s));
    uint un10 = u0 << s;
    uint un1 = un10 >> 16, un0 = un10 & 0xffff;
    uint q1 = un32 / vn1, rhat = un32 - q1 * vn1;
    while (q1 >= b || q1 * vn0 > b * rhat + un1) {
        q1 -= 1;
        rhat += vn1;
        if (rhat >= b) break;
    }
    uint un21 = un32 * b + un1 - q1 * v;
    uint q0 = un21 / vn1;
    rhat = un21 - q0 * vn1;
    while (q0 >= b || q0 * vn0 > b * rhat + un0) {
        q0 -= 1;
        rhat += vn1;
        if (rhat >= b) break;
    }
    return q1 * b + q0;
}

// n / d for d != 0, d < 2^32; the remainder goes to `rem`.
inline ulong udiv64_32(ulong n, uint d, thread uint &rem) {
    uint hi = uint(n >> 32), lo = uint(n);
    uint qh = hi / d, r = hi - qh * d;
    uint ql = divlu(r, lo, d);
    rem = lo - ql * d;
    return (ulong(qh) << 32) | ql;
}

// a / d for d != 0, d < 2^32, rounded toward zero (Rust's i64 division).
inline long sdiv64_32(long a, uint d) {
    uint rem;
    ulong q = udiv64_32(a < 0 ? 0 - as_type<ulong>(a) : as_type<ulong>(a), d, rem);
    return a < 0 ? -as_type<long>(q) : as_type<long>(q);
}

// ---------------------------------------------------------------------------------
// 128-bit integers, two's complement, as two 64-bit words.

struct wide { ulong lo; ulong hi; };

inline wide wide_of(long v) { return wide{as_type<ulong>(v), as_type<ulong>(v >> 63)}; }
inline wide add_wide(wide a, wide b) {
    ulong lo = a.lo + b.lo;
    return wide{lo, a.hi + b.hi + ulong(lo < b.lo)};
}
inline wide neg_wide(wide a) {
    ulong lo = ~a.lo + 1;
    return wide{lo, ~a.hi + ulong(lo == 0)};
}
inline wide sub_wide(wide a, wide b) { return add_wide(a, neg_wide(b)); }
inline bool is_neg(wide a) { return (a.hi >> 63) != 0; }
inline bool is_zero(wide a) { return (a.lo | a.hi) == 0; }
// Unsigned a < b.
inline bool less(wide a, wide b) { return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo); }
// Shifts by 0..127.
inline wide shl(wide a, uint s) {
    if (s == 0) return a;
    if (s >= 64) return wide{0, a.lo << (s - 64)};
    return wide{a.lo << s, (a.hi << s) | (a.lo >> (64 - s))};
}
inline wide shr(wide a, uint s) {
    if (s == 0) return a;
    if (s >= 64) return wide{a.hi >> (s - 64), 0};
    return wide{(a.lo >> s) | (a.hi << (64 - s)), a.hi >> s};
}
inline wide sar(wide a, uint s) {
    if (s == 0) return a;
    long h = as_type<long>(a.hi);
    if (s >= 64) return wide{as_type<ulong>(h >> (s - 64)), as_type<ulong>(h >> 63)};
    return wide{(a.lo >> s) | (a.hi << (64 - s)), as_type<ulong>(h >> s)};
}
// The exact product of two signed 64-bit values.
inline wide mul_wide(long a, long b) { return wide{as_type<ulong>(a) * as_type<ulong>(b), as_type<ulong>(mulhi(a, b))}; }
// a * b, wrapping.
inline wide mul_wide_u(wide a, ulong b) { return wide{a.lo * b, mulhi(a.lo, b) + a.hi * b}; }
inline uint clz_wide(wide a) { return a.hi != 0 ? uint(clz(a.hi)) : 64 + uint(clz(a.lo)); }

// n / d for d < 2^32, d != 0: long division by 32-bit digits.
inline wide udiv_small(wide n, uint d) {
    uint digits[4] = {uint(n.hi >> 32), uint(n.hi), uint(n.lo >> 32), uint(n.lo)};
    uint r = 0, q[4];
    for (uint i = 0; i < 4; i++) {
        q[i] = divlu(r, digits[i], d);
        r = digits[i] - q[i] * d;
    }
    return wide{(ulong(q[2]) << 32) | q[3], (ulong(q[0]) << 32) | q[1]};
}

// n / d, unsigned, d != 0.
inline wide udiv(wide n, wide d) {
    wide q = wide{0, 0};
    if (less(n, d)) return q;
    if (d.hi == 0 && (d.lo >> 32) == 0) return udiv_small(n, uint(d.lo));
    if (n.hi == 0) {
        // Both fit in 64 bits: the same long division on 64-bit words.
        ulong nn = n.lo, dd = d.lo, qq = 0;
        uint shift = uint(clz(dd)) - uint(clz(nn));
        dd <<= shift;
        for (uint i = 0; i <= shift; i++) {
            qq <<= 1;
            if (nn >= dd) {
                nn -= dd;
                qq |= 1;
            }
            dd >>= 1;
        }
        return wide{qq, 0};
    }
    uint shift = clz_wide(d) - clz_wide(n);
    d = shl(d, shift);
    for (uint i = 0; i <= shift; i++) {
        q = shl(q, 1);
        if (!less(n, d)) {
            n = sub_wide(n, d);
            q.lo |= 1;
        }
        d = shr(d, 1);
    }
    return q;
}
// n / d, signed, rounded toward zero (Rust's i128 division), d != 0.
inline wide sdiv(wide n, wide d) {
    bool neg = is_neg(n) != is_neg(d);
    wide q = udiv(is_neg(n) ? neg_wide(n) : n, is_neg(d) ? neg_wide(d) : d);
    return neg ? neg_wide(q) : q;
}
// rshift_round_wide: (a + 2^(s-1)) >> s, truncated to 64 bits.
inline long round_wide(wide a, uint s) { return as_type<long>(sar(add_wide(a, shl(wide{1, 0}, s - 1)), s).lo); }
inline long round30(wide a) { return round_wide(a, 30); }
inline bool fits64(wide a) { return a.hi == as_type<ulong>(as_type<long>(a.lo) >> 63); }
// clamp_i64 and saturate_wide.
inline long clamp64(wide a) { return fits64(a) ? as_type<long>(a.lo) : (is_neg(a) ? LMIN : LMAX); }
inline int sat32w(wide a) { return sat32(clamp64(a)); }

// isqrt_u128 for n < 2^64: the same steps on 64-bit words.
inline ulong isqrt64(ulong x) {
    // The largest power of 4 not above x (0 for x = 0).
    ulong r = 0, bit = x == 0 ? 0 : 1ul << ((63 - uint(clz(x))) & ~1u);
    while (bit != 0) {
        if (x >= r + bit) {
            x -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}

// isqrt_u128.
inline wide isqrt(wide n) {
    if (n.hi == 0) return wide{isqrt64(n.lo), 0};
    // The largest power of 4 not above n.
    wide x = n, r = wide{0, 0}, bit = shl(wide{1, 0}, (127 - clz_wide(n)) & ~1u);
    while (!is_zero(bit)) {
        wide rb = add_wide(r, bit);
        if (!less(x, rb)) {
            x = sub_wide(x, rb);
            r = add_wide(shr(r, 1), bit);
        } else {
            r = shr(r, 1);
        }
        bit = shr(bit, 2);
    }
    return r;
}

// engine::rms_q30.
inline wide rms_q30(wide sum_sq, uint n, uint frac, uint eps_q32) {
    wide eps = shl(wide{eps_q32, 0}, 2 * frac - 32);
    wide num = add_wide(sum_sq, mul_wide_u(eps, n));
    wide scaled = 2 * frac <= 60 ? shl(num, 60 - 2 * frac) : shr(num, 2 * frac - 60);
    wide r = isqrt(udiv(scaled, wide{n, 0}));
    return is_zero(r) ? wide{1, 0} : r;
}

// ---------------------------------------------------------------------------------
// The fixed-point functions of fixed.rs.

constant long ONE = 1l << 30;
constant long LN2 = 744261118l;
constant long EXP_CUTOFF = 32l << 30;

// The values of the series stay in [0, 2^30], so 32-bit division gives the same
// quotients as the 64-bit division of the CPU code.
inline long exp_neg_q30(long n) {
    if (n <= 0) return ONE;
    if (n >= EXP_CUTOFF) return 0;
    uint r;
    uint k = uint(udiv64_32(ulong(n), uint(LN2), r));
    // t in (0, 2^30] and r < 2^30, so (r * t) >> 30 < 2^30.
    uint t = uint(ONE);
#pragma unroll
    for (uint i = 12; i >= 1; i--) t = uint(ONE) - uint((ulong(r) * t) >> 30) / i;
    return long(t) >> k;
}
inline long exp_neg(long n, uint frac) {
    if (n <= 0) return ONE;
    if (n >= (EXP_CUTOFF >> (30 - frac))) return 0;
    return exp_neg_q30(n << (30 - frac));
}
// e in [0, 2^30]: the denominator is below 2^32 and the quotient at most 2^30.
inline long sigmoid_from_exp(long e, bool non_negative) {
    uint den = uint(ONE + e);
    ulong num = ulong(non_negative ? ONE : e) << 30;
    return long(divlu(uint(num >> 32), uint(num), den));
}
inline long sigmoid_q30(int x) {
    long v = long(x);
    return sigmoid_from_exp(exp_neg(v < 0 ? -v : v, 20), x >= 0);
}
inline long sigmoid_q30_wide(long x) { return sigmoid_from_exp(exp_neg_q30(sat_abs(x)), x >= 0); }
inline int silu(int x) { return trunc32(rshift_round(long(x) * sigmoid_q30(x), 30)); }
// t < 2^29, s < 2^28 and p < 2^31 throughout.
inline long ln1p_q30(long u) {
    u = u < 0 ? 0 : (u > ONE ? ONE : u);
    ulong num = ulong(u) << 30;
    ulong t = divlu(uint(num >> 32), uint(num), uint(2 * ONE + u));
    ulong s = (t * t) >> 30;
    ulong p = 0;
#pragma unroll
    for (uint i = 0; i <= 10; i++) p = uint(ONE) / (2 * (10 - i) + 1) + ((s * p) >> 30);
    return long(2 * ((t * p) >> 30));
}
inline long softplus_q30(long x) { return sat_add(max64(x, 0), ln1p_q30(exp_neg_q30(sat_abs(x)))); }

// ---------------------------------------------------------------------------------
// Sums over a threadgroup of 256 threads (8 SIMD groups); every thread gets the result.

inline wide simd_total(wide a) {
    for (ushort d = 16; d > 0; d >>= 1) a = add_wide(a, wide{shuffle_xor(a.lo, d), shuffle_xor(a.hi, d)});
    return a;
}
inline wide group_total(wide a, threadgroup wide *tmp, uint simd, uint lane) {
    a = simd_total(a);
    if (lane == 0) tmp[simd] = a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    wide s = wide{0, 0};
    for (uint i = 0; i < 8; i++) s = add_wide(s, tmp[i]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// ---------------------------------------------------------------------------------
// Matrix products. out = rshift_round(wrapping row sum, shift), then per `mode`:
// 0 stored as long, 1 added to out (wrapping), 2 saturated to int.

struct Params {
    uint rows;
    uint cols;
    uint count;
    uint offset;
    uint shift;
    uint mode;
    // Rows and inputs start 16-byte aligned and hold a multiple of 8 columns.
    uint aligned;
};

inline void store(device long *out, ulong i, ulong sum, constant Params &p) {
    long v = as_type<long>(sum + (1ul << (p.shift - 1))) >> p.shift;
    if (p.mode == 0) out[i] = v;
    else if (p.mode == 1) out[i] = add64(out[i], v);
    else ((device int *)out)[i] = sat32(v);
}

// The value a packed weight stands for: an 11-bit mantissa times a power of two.
inline int unpack(short p) {
    return int(uint(int(p) >> 5) << uint(int(p) & 31));
}

// Weights are passed as a pointer to their first element (short: packed, int: wide)
// or as a Compact (model::Compact). load8 and load1 read elements by index, with the
// exceptions of a compact matrix as 0 (`extra` adds their products); load reads one
// element (row, col) as it is.

struct Compact {
    const device uchar *mant;
    const device uchar *exp;
    const device uchar *base;
    const device uint *row_start;
    const device uint *col;
    const device int *val;
};

// model::decode.
inline int decode(uint m, uint x, uint base) {
    int v = x == 15 ? 0 : int(((128 | (m & 127)) << ((base + x) & 31)) >> 7);
    return (m & 128) ? -v : v;
}

inline int load(const device short *w, uint row, uint col, uint cols) { return unpack(w[ulong(row) * cols + col]); }
inline int load(const device int *w, uint row, uint col, uint cols) { return w[ulong(row) * cols + col]; }
inline int load(Compact w, uint row, uint col, uint cols) {
    const ulong i = ulong(row) * cols + col;
    const uint m = w.mant[i], x = (w.exp[i / 2] >> (4 * (i % 2))) & 15;
    if (x == 15 && m != 0) {
        // An exception: find its column among those of the row.
        uint lo = w.row_start[row], hi = w.row_start[row + 1];
        while (hi - lo > 1) {
            uint mid = (lo + hi) / 2;
            if (w.col[mid] <= col) lo = mid; else hi = mid;
        }
        return w.val[lo];
    }
    return decode(m, x, w.base[i / 32]);
}

// Element i, exceptions of a compact matrix as 0.
inline int load1(const device short *w, ulong i) { return unpack(w[i]); }
inline int load1(const device int *w, ulong i) { return w[i]; }
inline int load1(Compact w, ulong i) { return decode(w.mant[i], (w.exp[i / 2] >> (4 * (i % 2))) & 15, w.base[i / 32]); }

// The exceptions of a row times x, every 32nd of them from `lane` on (wrapping).
inline ulong extra(const device short *, uint, uint, const device int *) { return 0; }
inline ulong extra(const device int *, uint, uint, const device int *) { return 0; }
inline ulong extra(Compact w, uint row, uint lane, const device int *x) {
    ulong acc = 0;
    for (uint e = w.row_start[row] + lane; e < w.row_start[row + 1]; e += 32) acc += ulong(long(w.val[e]) * long(x[w.col[e]]));
    return acc;
}

// Elements i..i+8, 16-byte aligned.
inline void load8(const device short *w, ulong i, thread int *a) {
    uint4 raw = *(const device uint4 *)(w + i);
    for (uint k = 0; k < 4; k++) {
        short2 two = as_type<short2>(raw[k]);
        a[2 * k] = unpack(two.x);
        a[2 * k + 1] = unpack(two.y);
    }
}
inline void load8(Compact w, ulong i, thread int *a) {
    const uint2 m = *(const device uint2 *)(w.mant + i);
    const uint x = *(const device uint *)(w.exp + i / 2), base = w.base[i / 32];
    for (uint k = 0; k < 8; k++) a[k] = decode(((k < 4 ? m.x : m.y) >> (8 * (k % 4))) & 255, (x >> (4 * k)) & 15, base);
}
inline void load8(const device int *w, ulong i, thread int *a) {
    const device int4 *v = (const device int4 *)(w + i);
    int4 lo = v[0], hi = v[1];
    for (uint k = 0; k < 4; k++) {
        a[k] = lo[k];
        a[4 + k] = hi[k];
    }
}

// acc + a * b, wrapping. The product itself always fits in 63 bits.
inline ulong mac(ulong acc, int a, int b) { return acc + ulong(long(a) * long(b)); }

// One SIMD group per weight row; each lane handles every 32nd column. Used for few
// input vectors (at most 4), where reading the weights is what takes time.
template <typename P>
inline void gemv(P w, const device int *x, device long *out, constant Params &p, uint row, uint lane) {
    if (row >= p.rows) return;
    const ulong at = ulong(row) * p.cols;
    ulong acc[4] = {0, 0, 0, 0};
    for (uint t = 0; t < p.count && t < 4; t++) acc[t] = extra(w, row, lane, x + ulong(t) * p.cols);
    if (p.aligned) {
        // 8 columns per lane and step, two steps at a time.
        uint c = lane * 8;
        for (; c + 256 < p.cols; c += 512) {
            int a[8], a2[8], b[8];
            load8(w, at + c, a);
            load8(w, at + c + 256, a2);
            for (uint t = 0; t < 4; t++) {
                if (t < p.count) {
                    load8(x, ulong(t) * p.cols + c, b);
                    for (uint k = 0; k < 8; k++) acc[t] = mac(acc[t], a[k], b[k]);
                    load8(x, ulong(t) * p.cols + c + 256, b);
                    for (uint k = 0; k < 8; k++) acc[t] = mac(acc[t], a2[k], b[k]);
                }
            }
        }
        if (c < p.cols) {
            int a[8], b[8];
            load8(w, at + c, a);
            for (uint t = 0; t < 4; t++) {
                if (t < p.count) {
                    load8(x, ulong(t) * p.cols + c, b);
                    for (uint k = 0; k < 8; k++) acc[t] = mac(acc[t], a[k], b[k]);
                }
            }
        }
    } else {
        for (uint c = lane; c < p.cols; c += 32) {
            int a = load1(w, at + c);
            for (uint t = 0; t < 4; t++) {
                if (t < p.count) acc[t] = mac(acc[t], a, x[ulong(t) * p.cols + c]);
            }
        }
    }
    for (uint t = 0; t < p.count && t < 4; t++) {
        ulong v = acc[t];
        for (ushort d = 16; d > 0; d >>= 1) v += shuffle_xor(v, d);
        if (lane == 0) store(out, ulong(t) * p.rows + row, v, p);
    }
}

// One input vector, aligned rows: each SIMD group computes GEMV1_ROWS rows, each lane
// 8 columns per step.
#define GEMV1_ROWS 1
#define GEMV1_SIMDS 8
template <typename P>
inline void gemv1(P w, const device int *x, device long *out, constant Params &p, uint first, uint lane) {
    ulong acc[GEMV1_ROWS];
    for (uint r = 0; r < GEMV1_ROWS; r++) acc[r] = first + r < p.rows ? extra(w, first + r, lane, x) : 0;
    const ulong at = ulong(first) * p.cols;
    for (uint c = lane * 8; c < p.cols; c += 256) {
        int b[8];
        load8(x, c, b);
        for (uint r = 0; r < GEMV1_ROWS; r++) {
            if (first + r < p.rows) {
                int a[8];
                load8(w, at + ulong(r) * p.cols + c, a);
                for (uint k = 0; k < 8; k++) acc[r] = mac(acc[r], a[k], b[k]);
            }
        }
    }
    for (uint r = 0; r < GEMV1_ROWS; r++) {
        ulong v = acc[r];
        for (ushort d = 16; d > 0; d >>= 1) v += shuffle_xor(v, d);
        if (lane == 0 && first + r < p.rows) store(out, first + r, v, p);
    }
}

kernel void gemv1_packed(const device short *w [[buffer(0)]], const device int *x [[buffer(1)]],
                         device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    gemv1(w + p.offset, x, out, p, (group * GEMV1_SIMDS + simd) * GEMV1_ROWS, lane);
}

kernel void gemv1_wide(const device int *w [[buffer(0)]], const device int *x [[buffer(1)]],
                       device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                       uint group [[threadgroup_position_in_grid]],
                       uint simd [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    gemv1(w + p.offset, x, out, p, (group * GEMV1_SIMDS + simd) * GEMV1_ROWS, lane);
}

#define COMPACT_ARGS const device uchar *exp [[buffer(4)]], const device uchar *base [[buffer(5)]], \
    const device uint *row_start [[buffer(6)]], const device uint *col [[buffer(7)]], const device int *val [[buffer(8)]]
#define COMPACT(mant) (Compact{mant, exp, base, row_start, col, val})

kernel void gemv1_compact(const device uchar *w [[buffer(0)]], const device int *x [[buffer(1)]],
                          device long *out [[buffer(2)]], constant Params &p [[buffer(3)]], COMPACT_ARGS,
                          uint group [[threadgroup_position_in_grid]],
                          uint simd [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    gemv1(COMPACT(w), x, out, p, (group * GEMV1_SIMDS + simd) * GEMV1_ROWS, lane);
}

kernel void gemv_compact(const device uchar *w [[buffer(0)]], const device int *x [[buffer(1)]],
                         device long *out [[buffer(2)]], constant Params &p [[buffer(3)]], COMPACT_ARGS,
                         uint group [[threadgroup_position_in_grid]],
                         uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    gemv(COMPACT(w), x, out, p, group * 8 + simd, lane);
}

kernel void gemv_packed(const device short *w [[buffer(0)]], const device int *x [[buffer(1)]],
                        device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint group [[threadgroup_position_in_grid]],
                        uint simd [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    gemv(w + p.offset, x, out, p, group * 8 + simd, lane);
}

kernel void gemv_wide(const device int *w [[buffer(0)]], const device int *x [[buffer(1)]],
                      device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simd [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    gemv(w + p.offset, x, out, p, group * 8 + simd, lane);
}

// A tile of TM * 16 rows by TN * 16 input vectors per threadgroup of 256 threads, each
// computing TM x TN outputs. Columns are processed in chunks of KC staged in
// threadgroup memory; out-of-range elements are read as 0, which adds nothing.
#define TM 4
#define TN 4
#define KC 32
#define BM (TM * 16)
#define BN (TN * 16)

template <typename P>
inline void gemm(P w, const device int *x, device long *out, constant Params &p,
                 uint2 group, uint tid, threadgroup int (*ws)[BM + 1], threadgroup int (*xs)[BN + 1]) {
    const uint row0 = group.x * BM, t0 = group.y * BN;
    const uint tr = tid % 16, tt = tid / 16;
    ulong acc[TM][TN];
    for (uint i = 0; i < TM; i++)
        for (uint j = 0; j < TN; j++) acc[i][j] = 0;
    for (uint c0 = 0; c0 < p.cols; c0 += KC) {
        for (uint e = tid; e < BM * KC; e += 256) {
            uint r = e / KC, c = e % KC, col = c0 + c, row = row0 + r;
            ws[c][r] = (row < p.rows && col < p.cols) ? load(w, row, col, p.cols) : 0;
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
            if (row < p.rows && t < p.count) store(out, ulong(t) * p.rows + row, acc[i][j], p);
        }
    }
}

kernel void gemm_packed(const device short *w [[buffer(0)]], const device int *x [[buffer(1)]],
                        device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                        uint2 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ws[KC][BM + 1], xs[KC][BN + 1];
    gemm(w + p.offset, x, out, p, group, tid, ws, xs);
}

kernel void gemm_wide(const device int *w [[buffer(0)]], const device int *x [[buffer(1)]],
                      device long *out [[buffer(2)]], constant Params &p [[buffer(3)]],
                      uint2 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ws[KC][BM + 1], xs[KC][BN + 1];
    gemm(w + p.offset, x, out, p, group, tid, ws, xs);
}

kernel void gemm_compact(const device uchar *w [[buffer(0)]], const device int *x [[buffer(1)]],
                         device long *out [[buffer(2)]], constant Params &p [[buffer(3)]], COMPACT_ARGS,
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup int ws[KC][BM + 1], xs[KC][BN + 1];
    gemm(COMPACT(w), x, out, p, group, tid, ws, xs);
}

// ---------------------------------------------------------------------------------
// The other steps of the forward pass. `t` numbers the positions of the call; position
// t is at s.pos + t in the sequence.

struct Shape {
    long sqrt_head;
    uint count, pos, t0, offset, dim, hidden, eps;
    uint heads, kv_heads, head_dim, rot_half, q_stride, q_rows, kv_rows, att_out, halves, qk_norm, out_gate;
    uint v_heads, k_heads, kd, vd, taps, conv_dim, key_dim, value_dim;
};

#define POSITION \
    uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]], \
    uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]

// Token embeddings into the residual stream (Q24 to Q32).
template <typename P>
inline void embed(P emb, const device uint *tokens, device long *x, constant Shape &s, uint2 g, uint tid) {
    uint i = g.x * 256 + tid;
    if (i < s.dim) x[ulong(g.y) * s.dim + i] = shl64(load(emb, tokens[g.y], i, s.dim), 8);
}

kernel void embed_packed(constant Shape &s [[buffer(0)]], const device short *emb [[buffer(1)]],
                         const device uint *tokens [[buffer(2)]], device long *x [[buffer(3)]], POSITION) {
    embed(emb + s.offset, tokens, x, s, g, tid);
}

kernel void embed_wide(constant Shape &s [[buffer(0)]], const device int *emb [[buffer(1)]],
                       const device uint *tokens [[buffer(2)]], device long *x [[buffer(3)]], POSITION) {
    embed(emb + s.offset, tokens, x, s, g, tid);
}

kernel void embed_compact(constant Shape &s [[buffer(0)]], const device uchar *emb [[buffer(1)]],
                          const device uint *tokens [[buffer(2)]], device long *x [[buffer(3)]], COMPACT_ARGS, POSITION) {
    embed(COMPACT(emb), tokens, x, s, g, tid);
}

// engine::rmsnorm_residual. Every threadgroup computes the norm of its position and
// writes 256 of its outputs.
kernel void rmsnorm(constant Shape &s [[buffer(0)]], const device long *x [[buffer(1)]],
                    const device int *w [[buffer(2)]], device int *out [[buffer(3)]], POSITION) {
    threadgroup wide tmp[8];
    const device long *row = x + ulong(g.y) * s.dim;
    wide ss = wide{0, 0};
    for (uint i = tid; i < s.dim; i += 256) ss = add_wide(ss, mul_wide(row[i], row[i]));
    ss = group_total(ss, tmp, simd, lane);
    wide rms = shl(rms_q30(ss, s.dim, 32, s.eps), 6);
    uint i = g.x * 256 + tid;
    if (i < s.dim) out[ulong(g.y) * s.dim + i] = sat32w(sdiv(mul_wide(row[i], w[i]), rms));
}

// Per position and head: RMSNorm of queries and keys (engine::rmsnorm_head), then
// RoPE (engine::rope). Keys and values go to the caches. Threadgroups 0..heads are the
// query heads, the others the key/value heads.
kernel void attn_prep(constant Shape &s [[buffer(0)]], device int *q [[buffer(1)]], const device int *k [[buffer(2)]],
                      const device int *v [[buffer(3)]], device int *keys [[buffer(4)]], device int *vals [[buffer(5)]],
                      const device int *q_norm [[buffer(6)]], const device int *k_norm [[buffer(7)]],
                      const device int *cos [[buffer(8)]], const device int *sin [[buffer(9)]], POSITION) {
    threadgroup wide tmp[8];
    const uint t = g.y, pos = s.pos + t, hd = s.head_dim;
    device int *dst;
    const device int *src;
    const device int *w;
    if (g.x < s.heads) {
        dst = q + ulong(t) * s.q_rows + g.x * s.q_stride;
        src = dst;
        w = q_norm;
    } else {
        const uint at = (g.x - s.heads) * hd;
        src = k + ulong(t) * s.kv_rows + at;
        dst = keys + ulong(pos) * s.kv_rows + at;
        w = k_norm;
        for (uint i = tid; i < hd; i += 256) vals[ulong(pos) * s.kv_rows + at + i] = v[ulong(t) * s.kv_rows + at + i];
    }
    if (s.qk_norm) {
        wide ss = wide{0, 0};
        for (uint i = tid; i < hd; i += 256) ss = add_wide(ss, mul_wide(src[i], src[i]));
        ss = group_total(ss, tmp, simd, lane);
        wide rms = rms_q30(ss, hd, 20, s.eps);
        for (uint i = tid; i < hd; i += 256) dst[i] = sat32w(sdiv(shl(mul_wide(src[i], w[i]), 6), rms));
    } else if (g.x >= s.heads) {
        for (uint i = tid; i < hd; i += 256) dst[i] = src[i];
    }
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < s.rot_half; i += 256) {
        uint ia = s.halves ? i : 2 * i, ib = s.halves ? i + s.rot_half : 2 * i + 1;
        long a = dst[ia], b = dst[ib];
        long c = cos[ulong(pos) * s.rot_half + i], sn = sin[ulong(pos) * s.rot_half + i];
        dst[ia] = sat32(rshift_round(a * c - b * sn, 30));
        dst[ib] = sat32(rshift_round(a * sn + b * c, 30));
    }
}

// engine::attention_head for query head g.x at position s.t0 + g.y. `scores` holds
// s.pos + s.count values per (position of this dispatch, head).
kernel void attention(constant Shape &s [[buffer(0)]], const device int *q [[buffer(1)]],
                      const device int *keys [[buffer(2)]], const device int *vals [[buffer(3)]],
                      device long *scores [[buffer(4)]], device int *out [[buffer(5)]], POSITION) {
    threadgroup long tmax[8];
    threadgroup ulong tsum[8];
    const uint h = g.x, t = s.t0 + g.y, visible = s.pos + t + 1, hd = s.head_dim;
    const device int *qh = q + ulong(t) * s.q_rows + h * s.q_stride;
    const uint kv = (h / (s.heads / s.kv_heads)) * hd;
    device long *sc = scores + (ulong(g.y) * s.heads + h) * (s.pos + s.count);
    // Scores (one SIMD group per cached position) and their maximum.
    long mx = LMIN;
    for (uint j = simd; j < visible; j += 8) {
        const device int *kr = keys + ulong(j) * s.kv_rows + kv;
        ulong acc = 0;
        for (uint i = lane; i < hd; i += 32) acc = mac(acc, qh[i], kr[i]);
        for (ushort d = 16; d > 0; d >>= 1) acc += shuffle_xor(acc, d);
        long score = sdiv64_32(as_type<long>(acc), uint(s.sqrt_head));
        if (lane == 0) sc[j] = score;
        mx = max64(mx, score);
    }
    if (lane == 0) tmax[simd] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    for (uint i = 0; i < 8; i++) mx = max64(mx, tmax[i]);
    // softmax_q30.
    ulong sum = 0;
    for (uint j = tid; j < visible; j += 256) {
        long e = exp_neg(sat_sub(mx, sc[j]), 24);
        sc[j] = e;
        sum += ulong(e);
    }
    for (ushort d = 16; d > 0; d >>= 1) sum += shuffle_xor(sum, d);
    if (lane == 0) tsum[simd] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = 0;
    for (uint i = 0; i < 8; i++) sum += tsum[i];
    for (uint j = tid; j < visible; j += 256) sc[j] = (sc[j] << 30) / as_type<long>(sum);
    threadgroup_barrier(mem_flags::mem_device);
    // The weighted sum of the values, one output per thread.
    for (uint i = tid; i < hd; i += 256) {
        ulong acc = 0;
        for (uint j = 0; j < visible; j++) acc += ulong(sc[j] * long(vals[ulong(j) * s.kv_rows + kv + i]));
        long value = rshift_round(as_type<long>(acc), 30);
        if (s.out_gate) value = rshift_round(value * sigmoid_q30(qh[hd + i]), 30);
        out[ulong(t) * s.att_out + h * hd + i] = sat32(value);
    }
}

// Row r of the convolution's input: the kept inputs, then the new ones.
inline long history(const device int *state, const device int *mixed, constant Shape &s, uint r, uint c) {
    uint keep = s.taps - 1;
    return r < keep ? state[ulong(r) * s.conv_dim + c] : mixed[ulong(r - keep) * s.conv_dim + c];
}

// Causal depthwise convolution and SiLU (engine::Session::delta). The threads of the
// first position also store the inputs the next call needs.
kernel void conv(constant Shape &s [[buffer(0)]], const device int *mixed [[buffer(1)]], const device int *w [[buffer(2)]],
                 const device int *state [[buffer(3)]], device int *next [[buffer(4)]], device int *out [[buffer(5)]],
                 POSITION) {
    const uint c = g.x * 256 + tid, t = g.y;
    if (c >= s.conv_dim) return;
    ulong acc = 0;
    for (uint j = 0; j < s.taps; j++) acc += ulong(long(w[ulong(c) * s.taps + j]) * history(state, mixed, s, t + j, c));
    out[ulong(t) * s.conv_dim + c] = silu(sat32(rshift_round(as_type<long>(acc), 24)));
    if (t == 0) {
        for (uint r = 0; r + 1 < s.taps; r++) next[ulong(r) * s.conv_dim + c] = int(history(state, mixed, s, s.count + r, c));
    }
}

// Threadgroup kh < k_heads: engine::key_query of key head kh. Threadgroup k_heads:
// engine::decay_beta of every value head.
kernel void delta_prep(constant Shape &s [[buffer(0)]], const device int *qkv [[buffer(1)]],
                       const device long *b [[buffer(2)]], const device long *a [[buffer(3)]],
                       const device int *dt_bias [[buffer(4)]], const device int *a_exp [[buffer(5)]],
                       device long *key [[buffer(6)]], device long *query [[buffer(7)]], device long2 *gates [[buffer(8)]],
                       POSITION) {
    threadgroup wide tmp[8];
    const uint t = g.y;
    if (g.x == s.k_heads) {
        for (uint h = tid; h < s.v_heads; h += 256) {
            ulong i = ulong(t) * s.v_heads + h;
            long rate = softplus_q30(sat_add(a[i], shl64(dt_bias[h], 6)));
            long decay = exp_neg_q30(round_wide(mul_wide(rate, a_exp[h]), 24));
            gates[i] = long2(decay, sigmoid_q30_wide(b[i]));
        }
        return;
    }
    const uint kh = g.x;
    const device int *qr = qkv + ulong(t) * s.conv_dim + kh * s.kd;
    const device int *kr = qr + s.key_dim;
    wide sq = wide{0, 0}, sk = wide{0, 0};
    for (uint i = tid; i < s.kd; i += 256) {
        sq = add_wide(sq, mul_wide(qr[i], qr[i]));
        sk = add_wide(sk, mul_wide(kr[i], kr[i]));
    }
    sq = group_total(sq, tmp, simd, lane);
    sk = group_total(sk, tmp, simd, lane);
    // L2_EPS_Q40.
    const wide eps = wide{1099512, 0};
    wide k_den = isqrt(shl(add_wide(sk, eps), 20));
    wide q_den = isqrt(shl(mul_wide_u(add_wide(sq, eps), s.kd), 20));
    if (is_zero(k_den)) k_den = wide{1, 0};
    if (is_zero(q_den)) q_den = wide{1, 0};
    const ulong at = (ulong(t) * s.k_heads + kh) * s.kd;
    for (uint i = tid; i < s.kd; i += 256) {
        key[at + i] = clamp64(sdiv(shl(wide_of(kr[i]), 40), k_den));
        query[at + i] = clamp64(sdiv(shl(wide_of(qr[i]), 40), q_den));
    }
}

// The recurrent memory of gated delta layers (engine::delta_head). Column j of value
// head h evolves on its own over all positions; one SIMD group handles one column,
// each lane every 32nd row. The memory is read from `mem` and written to `next`.
// mem: [v_heads][vd][kd] (by column, unlike on the CPU); key, query: [count][k_heads][kd]; gates: [count][v_heads]
// pairs (decay, beta); values in qkv; core: [count][v_heads][vd].
kernel void delta(constant Shape &p [[buffer(0)]], const device long *mem [[buffer(1)]], device long *next [[buffer(2)]],
                  const device long *key [[buffer(3)]], const device long *query [[buffer(4)]],
                  const device long2 *gates [[buffer(5)]], const device int *qkv [[buffer(6)]],
                  device long *core [[buffer(7)]],
                  uint group [[threadgroup_position_in_grid]],
                  uint simd [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
    const uint column = group * 4 + simd;
    if (column >= p.v_heads * p.vd) return;
    const uint h = column / p.vd, j = column % p.vd, kh = h / (p.v_heads / p.k_heads);
    const ulong base = ulong(column) * p.kd;
    long s[8];
    for (uint r = 0; r < 8; r++) {
        uint i = lane + 32 * r;
        s[r] = i < p.kd ? mem[base + i] : 0;
    }
    for (uint t = 0; t < p.count; t++) {
        const device long *k = key + (ulong(t) * p.k_heads + kh) * p.kd;
        const device long *q = query + (ulong(t) * p.k_heads + kh) * p.kd;
        const long2 g = gates[ulong(t) * p.v_heads + h];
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
        long value = qkv[ulong(t) * p.conv_dim + 2 * p.key_dim + h * p.vd + j];
        long error = as_type<long>((as_type<ulong>(value) << 12) - as_type<ulong>(round30(acc)));
        long dv = round30(mul_wide(error, g.y));
        wide read = wide{0, 0};
        for (uint r = 0; r < 8; r++) {
            uint i = lane + 32 * r;
            if (i < p.kd) {
                s[r] = add64(s[r], round30(mul_wide(k[i], dv)));
                read = add_wide(read, mul_wide(s[r], q[i]));
            }
        }
        read = simd_total(read);
        if (lane == 0) core[(ulong(t) * p.v_heads + h) * p.vd + j] = round30(read);
    }
    for (uint r = 0; r < 8; r++) {
        uint i = lane + 32 * r;
        if (i < p.kd) next[base + i] = s[r];
    }
}

// engine::head_output of value head g.x at position g.y.
kernel void head_output(constant Shape &s [[buffer(0)]], const device long *core [[buffer(1)]],
                        const device int *z [[buffer(2)]], const device int *gnorm [[buffer(3)]],
                        device int *out [[buffer(4)]], POSITION) {
    threadgroup wide tmp[8];
    const ulong at = (ulong(g.y) * s.v_heads + g.x) * s.vd;
    wide ss = wide{0, 0};
    for (uint j = tid; j < s.vd; j += 256) ss = add_wide(ss, mul_wide(core[at + j], core[at + j]));
    ss = group_total(ss, tmp, simd, lane);
    wide rms = shl(rms_q30(ss, s.vd, 32, s.eps), 6);
    for (uint j = tid; j < s.vd; j += 256) {
        long n = sat32w(sdiv(mul_wide(core[at + j], gnorm[j]), rms));
        out[at + j] = sat32(rshift_round(n * long(silu(z[at + j])), 20));
    }
}

// engine::mlp_hidden.
kernel void mlp(constant Shape &s [[buffer(0)]], const device long *gate [[buffer(1)]],
                const device long *up [[buffer(2)]], device int *out [[buffer(3)]], POSITION) {
    const uint i = g.x * 256 + tid;
    if (i >= s.hidden) return;
    const ulong at = ulong(g.y) * s.hidden + i;
    out[at] = sat32(rshift_round(long(silu(sat32(gate[at]))) * long(sat32(up[at])), 20));
}
"#;

    /// The kernels, in the order of [`KERNELS`].
    #[derive(Clone, Copy)]
    enum Kernel {
        GemvPacked,
        GemvWide,
        GemmPacked,
        GemmWide,
        Delta,
        EmbedPacked,
        EmbedWide,
        RmsNorm,
        AttnPrep,
        Attention,
        Conv,
        DeltaPrep,
        HeadOutput,
        Mlp,
        Gemv1Packed,
        Gemv1Wide,
        Gemv1Compact,
        GemvCompact,
        GemmCompact,
        EmbedCompact,
    }

    /// Names and threads per threadgroup.
    const KERNELS: [(&CStr, usize); 20] = [
        (c"gemv_packed", GEMV_ROWS * 32),
        (c"gemv_wide", GEMV_ROWS * 32),
        (c"gemm_packed", 256),
        (c"gemm_wide", 256),
        (c"delta", DELTA_COLUMNS * 32),
        (c"embed_packed", GROUP),
        (c"embed_wide", GROUP),
        (c"rmsnorm", GROUP),
        (c"attn_prep", GROUP),
        (c"attention", GROUP),
        (c"conv", GROUP),
        (c"delta_prep", GROUP),
        (c"head_output", GROUP),
        (c"mlp", GROUP),
        (c"gemv1_packed", GEMV1_SIMDS * 32),
        (c"gemv1_wide", GEMV1_SIMDS * 32),
        (c"gemv1_compact", GEMV1_SIMDS * 32),
        (c"gemv_compact", GEMV_ROWS * 32),
        (c"gemm_compact", 256),
        (c"embed_compact", GROUP),
    ];

    #[repr(C)]
    struct Params {
        rows: u32,
        cols: u32,
        count: u32,
        offset: u32,
        shift: u32,
        mode: u32,
        aligned: u32,
    }

    /// What [`Params::mode`] does with a product.
    #[derive(Clone, Copy)]
    enum Mode {
        /// Store it as `i64`.
        Store = 0,
        /// Add it to the `i64` already there (wrapping).
        Add = 1,
        /// Store it saturated to `i32`.
        Saturate = 2,
    }

    /// The dimensions of the model and of the call, as the kernels see them.
    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct Shape {
        sqrt_head: i64,
        count: u32,
        pos: u32,
        t0: u32,
        offset: u32,
        dim: u32,
        hidden: u32,
        eps: u32,
        heads: u32,
        kv_heads: u32,
        head_dim: u32,
        rot_half: u32,
        q_stride: u32,
        q_rows: u32,
        kv_rows: u32,
        att_out: u32,
        halves: u32,
        qk_norm: u32,
        out_gate: u32,
        v_heads: u32,
        k_heads: u32,
        kd: u32,
        vd: u32,
        taps: u32,
        conv_dim: u32,
        key_dim: u32,
        value_dim: u32,
    }

    impl Shape {
        /// `None` if a dimension does not fit the kernels.
        fn new(m: &Model) -> Option<Shape> {
            let n = |v: usize| u32::try_from(v).ok();
            Some(Shape {
                sqrt_head: isqrt_u128((m.head_dim as u128) << 32) as i64,
                count: 0,
                pos: 0,
                t0: 0,
                offset: 0,
                dim: n(m.dim)?,
                hidden: n(m.hidden_dim)?,
                eps: m.rms_eps_q32,
                heads: n(m.n_heads)?,
                kv_heads: n(m.n_kv_heads)?,
                head_dim: n(m.head_dim)?,
                rot_half: n(m.rotary_dim / 2)?,
                q_stride: n(m.head_dim * (1 + m.out_gate as usize))?,
                q_rows: n(m.q_rows())?,
                kv_rows: n(m.kv_rows())?,
                att_out: n(m.att_out())?,
                halves: m.rope_halves.into(),
                qk_norm: m.qk_norm.into(),
                out_gate: m.out_gate.into(),
                v_heads: n(m.lin_v_heads)?,
                k_heads: n(m.lin_k_heads)?,
                kd: n(m.lin_k_dim)?,
                vd: n(m.lin_v_dim)?,
                taps: n(m.conv_kernel)?,
                conv_dim: n(m.conv_dim())?,
                key_dim: n(m.lin_k())?,
                value_dim: n(m.lin_v())?,
            })
        }
    }

    /// The device, its queue and the compiled kernels, shared by all sessions.
    struct Device {
        device: Id,
        queue: Id,
        pipelines: [Id; KERNELS.len()],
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

    unsafe fn ns_string(text: &CStr) -> Id {
        let class = objc_getClass(c"NSString".as_ptr());
        msg!(class, "stringWithUTF8String:", text.as_ptr() => *const c_char; Id)
    }

    /// Compile `source` and load the kernels `names`, each of which must allow
    /// `threads` threads per threadgroup.
    unsafe fn compile(device: Id, source: &str, kernels: &[(&CStr, usize)]) -> Result<Vec<Id>, String> {
        let source = std::ffi::CString::new(source).map_err(|e| e.to_string())?;
        let mut error: Id = std::ptr::null_mut();
        let library: Id = msg!(device, "newLibraryWithSource:options:error:",
            ns_string(&source) => Id, std::ptr::null_mut() => Id, &mut error => *mut Id; Id);
        if library.is_null() {
            return Err(format!("the kernels do not compile: {}", describe(error)));
        }
        let mut pipelines = Vec::new();
        let result = (|| {
            for &(name, threads) in kernels {
                let function: Id = msg!(library, "newFunctionWithName:", ns_string(name) => Id; Id);
                if function.is_null() {
                    return Err(format!("kernel {name:?} is missing"));
                }
                let mut error: Id = std::ptr::null_mut();
                let pipeline: Id = msg!(device, "newComputePipelineStateWithFunction:error:",
                    function => Id, &mut error => *mut Id; Id);
                release(function);
                if pipeline.is_null() {
                    return Err(format!("kernel {name:?} does not load: {}", describe(error)));
                }
                pipelines.push(pipeline);
                let limit: usize = msg!(pipeline, "maxTotalThreadsPerThreadgroup"; usize);
                if limit < threads {
                    return Err(format!("kernel {name:?} allows only {limit} threads per threadgroup"));
                }
            }
            Ok(())
        })();
        release(library);
        if let Err(e) = result {
            pipelines.into_iter().for_each(|p| release(p));
            return Err(e);
        }
        Ok(pipelines)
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
            let pipelines = compile(device, SOURCE, &KERNELS)?;
            let queue: Id = msg!(device, "newCommandQueue"; Id);
            if queue.is_null() {
                return Err("no command queue".into());
            }
            let pipelines = pipelines.try_into().map_err(|_| "kernels are missing")?;
            Ok(Device { device, queue, pipelines })
        }

        /// A new shared buffer of at least `len` bytes.
        unsafe fn buffer(&self, len: usize) -> Option<Id> {
            let buffer: Id = msg!(self.device, "newBufferWithLength:options:", len.max(16) => usize, SHARED => usize; Id);
            (!buffer.is_null()).then_some(buffer)
        }
    }

    /// Contents of a shared buffer.
    unsafe fn contents<T>(buffer: Id) -> *mut T {
        msg!(buffer, "contents"; *mut c_void).cast()
    }

    /// A weight matrix as the GPU sees it.
    struct Matrix {
        /// Per part (see [`parts`]): buffer and byte offset of the part in it.
        parts: Vec<(Id, usize)>,
        /// Index of the first element in the buffer of a wide or packed matrix.
        offset: u32,
        encoding: Encoding,
    }

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Encoding {
        Wide,
        Packed,
        Compact,
    }

    /// The state of one layer on the GPU. Buffers in pairs: the current state is in
    /// `[flip]`, a call writes the next one to `[1 - flip]`.
    enum Layer {
        /// Key/value caches with room for `rows` positions.
        Attention { keys: Id, vals: Id, rows: usize },
        Delta { conv: [Id; 2], memory: [Id; 2] },
    }

    /// Command buffers of one call, encoded one after the other.
    struct Batch {
        queue: Id,
        buffers: Vec<Id>,
        encoder: Id,
    }

    impl Batch {
        unsafe fn new(queue: Id) -> Option<Batch> {
            let mut batch = Batch { queue, buffers: Vec::new(), encoder: std::ptr::null_mut() };
            batch.start()?;
            Some(batch)
        }

        unsafe fn start(&mut self) -> Option<()> {
            let commands: Id = msg!(self.queue, "commandBuffer"; Id);
            if commands.is_null() {
                return None;
            }
            self.buffers.push(commands);
            self.encoder = msg!(commands, "computeCommandEncoderWithDispatchType:", CONCURRENT => usize; Id);
            (!self.encoder.is_null()).then_some(())
        }

        /// Work encoded after this starts once all work encoded before it is done (and
        /// its writes are visible). Dispatches between two barriers may run at the same
        /// time, so they must not depend on each other.
        unsafe fn barrier(&self) {
            msg!(self.encoder, "memoryBarrierWithScope:", BARRIER_BUFFERS => usize; ());
        }

        unsafe fn end(&mut self) {
            if !self.encoder.is_null() {
                msg!(self.encoder, "endEncoding"; ());
                self.encoder = std::ptr::null_mut();
            }
        }

        /// Submit what is encoded so far and continue in a new command buffer.
        unsafe fn split(&mut self) -> Option<()> {
            self.end();
            msg!(*self.buffers.last()?, "commit"; ());
            self.start()
        }

        /// Submit the rest and wait until everything is done.
        unsafe fn finish(mut self) -> Option<()> {
            self.end();
            msg!(*self.buffers.last()?, "commit"; ());
            let mut ok = true;
            for &commands in &self.buffers {
                msg!(commands, "waitUntilCompleted"; ());
                let status: usize = msg!(commands, "status"; usize);
                if status != COMPLETED && ok {
                    let error: Id = msg!(commands, "error"; Id);
                    eprintln!("GPU error: {}", describe(error));
                    ok = false;
                }
            }
            ok.then_some(())
        }

        unsafe fn bytes<T>(&self, value: &T, index: usize) {
            msg!(self.encoder, "setBytes:length:atIndex:", (value as *const T).cast::<c_void>() => *const c_void,
                size_of::<T>() => usize, index => usize; ());
        }

        unsafe fn buffer(&self, buffer: Id, offset: usize, index: usize) {
            msg!(self.encoder, "setBuffer:offset:atIndex:", buffer => Id, offset => usize, index => usize; ());
        }

        unsafe fn dispatch(&self, pipeline: Id, groups: (usize, usize), threads: usize) {
            let groups = Size { width: groups.0, height: groups.1, depth: 1 };
            let threads = Size { width: threads, height: 1, depth: 1 };
            msg!(self.encoder, "setComputePipelineState:", pipeline => Id; ());
            msg!(self.encoder, "dispatchThreadgroups:threadsPerThreadgroup:", groups => Size, threads => Size; ());
        }
    }

    // Commands of one call are encoded on the thread that owns the session.
    impl Drop for Batch {
        fn drop(&mut self) {
            // A command buffer must not be released while it is being encoded.
            unsafe { self.end() };
        }
    }

    /// GPU state of one session: views of the model's weights, the state of every
    /// layer and scratch buffers.
    pub struct Gpu {
        device: &'static Device,
        /// Keeps the memory the weight buffers point into alive.
        model: Arc<Model>,
        shape: Shape,
        /// Matrices by the address of their elements.
        matrices: HashMap<usize, Matrix>,
        /// The model's vectors (norm weights, RoPE tables, ...) in one buffer, and the
        /// byte offset of each by the address of its elements.
        vectors: Id,
        offsets: HashMap<usize, usize>,
        layers: Vec<Layer>,
        flip: usize,
        /// Buffers reused from call to call, with their sizes.
        scratch: Vec<(Id, usize)>,
        /// The buffers that show the GPU the matrices.
        owned: Vec<Id>,
    }

    // The buffers are only used by the thread that currently owns the session.
    unsafe impl Send for Gpu {}

    /// Scratch buffers of a forward pass.
    mod slot {
        pub const TOKENS: usize = 0;
        pub const X: usize = 1;
        pub const XN: usize = 2;
        pub const Q: usize = 3;
        pub const K: usize = 4;
        pub const V: usize = 5;
        pub const SCORES: usize = 6;
        pub const ATT: usize = 7;
        pub const MIXED: usize = 8;
        pub const QKV: usize = 9;
        pub const Z: usize = 10;
        pub const B: usize = 11;
        pub const A: usize = 12;
        pub const KEY: usize = 13;
        pub const QUERY: usize = 14;
        pub const GATES: usize = 15;
        pub const CORE: usize = 16;
        pub const HEADS: usize = 17;
        pub const GATE: usize = 18;
        pub const UP: usize = 19;
        pub const HIDDEN: usize = 20;
        pub const OUT: usize = 21;
        pub const LOGITS: usize = 22;
    }

    impl Gpu {
        /// `None` if there is no usable GPU or the model does not fit the kernels.
        /// The shape of `m` if there is a GPU and it can run `m`.
        fn supports(m: &Model) -> Option<(&'static Device, Shape)> {
            let device = Device::get()?;
            let has_delta = m.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta(_)));
            if has_delta && m.lin_k_dim > DELTA_MAX_KD {
                return None;
            }
            Some((device, Shape::new(m)?))
        }

        /// Whether sessions that ask for the GPU will run `model` on it (unless
        /// something fails later on, such as allocating its buffers).
        pub fn usable(model: &Model) -> bool {
            Gpu::supports(model).is_some()
        }

        pub fn new(model: &Arc<Model>) -> Option<Gpu> {
            let m = &**model;
            let (device, shape) = Gpu::supports(m)?;
            let mut gpu = Gpu {
                device,
                model: Arc::clone(model),
                shape,
                matrices: HashMap::new(),
                vectors: std::ptr::null_mut(),
                offsets: HashMap::new(),
                layers: Vec::new(),
                flip: 0,
                scratch: Vec::new(),
                owned: Vec::new(),
            };
            unsafe {
                for tensor in matrices(m) {
                    gpu.wrap(tensor)?;
                }
                gpu.copy_vectors()?;
            }
            Some(gpu)
        }

        /// Show the GPU a matrix in place, without copying it. Metal needs page-aligned
        /// memory, so the buffer covers the whole pages the matrix lies in and the
        /// matrix starts at an offset within it.
        unsafe fn wrap(&mut self, tensor: &Tensor) -> Option<()> {
            let all = parts(tensor);
            let key = all[0].0 as usize;
            if self.matrices.contains_key(&key) {
                return Some(());
            }
            let page = getpagesize() as usize;
            let mut wrapped: Vec<(Id, usize)> = Vec::new();
            for (ptr, len) in all {
                if len == 0 {
                    // Never read: any buffer will do.
                    wrapped.push(wrapped[0]);
                    continue;
                }
                let start = ptr as usize / page * page;
                let end = (ptr as usize + len).div_ceil(page) * page;
                let buffer: Id = msg!(self.device.device, "newBufferWithBytesNoCopy:length:options:deallocator:",
                    start as *mut c_void => *mut c_void, (end - start).max(page) => usize, SHARED => usize,
                    std::ptr::null_mut() => Id; Id);
                if buffer.is_null() {
                    return None;
                }
                self.owned.push(buffer);
                wrapped.push((buffer, ptr as usize - start));
            }
            let (encoding, element) = match tensor {
                Tensor::Wide(_) => (Encoding::Wide, 4),
                Tensor::Packed(_) => (Encoding::Packed, 2),
                Tensor::Compact(_) => (Encoding::Compact, 1),
            };
            let offset = if encoding == Encoding::Compact { 0 } else { u32::try_from(wrapped[0].1 / element).ok()? };
            self.matrices.insert(key, Matrix { parts: wrapped, offset, encoding });
            Some(())
        }

        /// Bind the elements of `matrix` at index `first` (the other parts of a compact
        /// matrix go to indices 4, 5, ...).
        unsafe fn bind(&self, batch: &Batch, matrix: &Matrix, first: usize) {
            match matrix.encoding {
                Encoding::Compact => {
                    batch.buffer(matrix.parts[0].0, matrix.parts[0].1, first);
                    for (i, &(buffer, offset)) in matrix.parts[1..].iter().enumerate() {
                        batch.buffer(buffer, offset, 4 + i);
                    }
                }
                _ => batch.buffer(matrix.parts[0].0, 0, first),
            }
        }

        fn matrix(&self, tensor: &Tensor) -> Option<&Matrix> {
            self.matrices.get(&(parts(tensor)[0].0 as usize))
        }

        /// Copy the model's vectors into one buffer.
        unsafe fn copy_vectors(&mut self) -> Option<()> {
            let m = Arc::clone(&self.model);
            let mut all: Vec<&[i32]> = vec![&m.final_norm, &m.rope_cos, &m.rope_sin];
            for layer in &m.layers {
                all.extend([&layer.norm1[..], &layer.norm2]);
                match &layer.mixer {
                    Mixer::Attention(a) => all.extend([&a.q_norm[..], &a.k_norm]),
                    Mixer::Delta(g) => all.extend([&g.conv[..], &g.a_exp, &g.dt_bias, &g.gnorm]),
                }
            }
            let mut packed: Vec<i32> = Vec::new();
            for v in all {
                // Starts 16-byte aligned.
                packed.resize(packed.len().next_multiple_of(4), 0);
                self.offsets.entry(v.as_ptr() as usize).or_insert(packed.len() * 4);
                packed.extend_from_slice(v);
            }
            self.vectors = self.device.buffer(packed.len() * 4)?;
            std::ptr::copy_nonoverlapping(packed.as_ptr(), contents(self.vectors), packed.len());
            Some(())
        }

        /// The buffer and byte offset of one of the model's vectors.
        fn vector(&self, v: &[i32]) -> (Id, usize) {
            (self.vectors, self.offsets.get(&(v.as_ptr() as usize)).copied().unwrap_or(0))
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
            std::ptr::copy_nonoverlapping(values.as_ptr(), contents(buffer), values.len());
            Some(buffer)
        }

        /// The first `len` values in scratch buffer `i`.
        unsafe fn download<T: Copy>(&self, i: usize, len: usize) -> &[T] {
            std::slice::from_raw_parts(contents(self.scratch[i].0), len)
        }

        /// Encode the product of `tensor` (with `cols` columns) with the `count` vectors
        /// at `input`, written to `output` as `mode` says.
        #[allow(clippy::too_many_arguments)]
        unsafe fn product(
            &self,
            batch: &Batch,
            tensor: &Tensor,
            input: (Id, usize),
            output: (Id, usize),
            cols: usize,
            count: usize,
            shift: u32,
            mode: Mode,
        ) -> Option<()> {
            if !(1..64).contains(&shift) {
                return None;
            }
            let matrix = self.matrix(tensor)?;
            let rows = tensor.len() / cols;
            // Rows and the input start 16-byte aligned (the planes of a compact matrix 8
            // and 4 bytes)?
            let first = match matrix.encoding {
                Encoding::Wide => matrix.offset as usize * 4,
                Encoding::Packed => matrix.offset as usize * 2,
                Encoding::Compact => matrix.parts[0].1 % 8 + matrix.parts[1].1 % 4,
            };
            let aligned = cols.is_multiple_of(8) && first.is_multiple_of(16) && input.1.is_multiple_of(16);
            let params = Params {
                rows: u32::try_from(rows).ok()?,
                cols: u32::try_from(cols).ok()?,
                count: u32::try_from(count).ok()?,
                offset: matrix.offset,
                shift,
                mode: mode as u32,
                aligned: aligned.into(),
            };
            self.bind(batch, matrix, 0);
            batch.buffer(input.0, input.1, 1);
            batch.buffer(output.0, output.1, 2);
            batch.bytes(&params, 3);
            let gemm = count > GEMV_MAX;
            let one = count == 1 && aligned;
            let kernel = match (one, gemm, matrix.encoding) {
                (true, _, Encoding::Packed) => Kernel::Gemv1Packed,
                (true, _, Encoding::Wide) => Kernel::Gemv1Wide,
                (true, _, Encoding::Compact) => Kernel::Gemv1Compact,
                (false, false, Encoding::Packed) => Kernel::GemvPacked,
                (false, false, Encoding::Wide) => Kernel::GemvWide,
                (false, false, Encoding::Compact) => Kernel::GemvCompact,
                (false, true, Encoding::Packed) => Kernel::GemmPacked,
                (false, true, Encoding::Wide) => Kernel::GemmWide,
                (false, true, Encoding::Compact) => Kernel::GemmCompact,
            };
            let pipeline = self.device.pipelines[kernel as usize];
            if one {
                batch.dispatch(pipeline, (rows.div_ceil(GEMV1_SIMDS * GEMV1_ROWS), 1), GEMV1_SIMDS * 32);
            } else if gemm {
                batch.dispatch(pipeline, (rows.div_ceil(TILE.0), count.div_ceil(TILE.1)), 256);
            } else {
                batch.dispatch(pipeline, (rows.div_ceil(GEMV_ROWS), 1), GEMV_ROWS * 32);
            }
            Some(())
        }

        /// Encode one of the other kernels with `buffers` (and their byte offsets) at
        /// indices 1, 2, ...
        unsafe fn op(&self, batch: &Batch, kernel: Kernel, shape: &Shape, buffers: &[(Id, usize)], groups: (usize, usize)) {
            batch.bytes(shape, 0);
            for (i, &(buffer, offset)) in buffers.iter().enumerate() {
                batch.buffer(buffer, offset, i + 1);
            }
            batch.dispatch(self.device.pipelines[kernel as usize], groups, KERNELS[kernel as usize].1);
        }

        /// Products of the matrices in `jobs` with the `count` input vectors in `x`, all
        /// of the same width, as `Pool::matmul` computes them: per matrix `count`
        /// vectors of wrapping row sums, each shifted right by the matrix's shift
        /// (rounded). `None` if the GPU fails.
        pub fn matmul(&mut self, jobs: &[(Weight, u32)], x: &[i32], count: usize) -> Option<Vec<Vec<i64>>> {
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let result = self.run_matmul(jobs, x, count);
                objc_autoreleasePoolPop(pool);
                result
            }
        }

        unsafe fn run_matmul(&mut self, jobs: &[(Weight, u32)], x: &[i32], count: usize) -> Option<Vec<Vec<i64>>> {
            let model = Arc::clone(&self.model);
            let cols = x.len() / count;
            let rows: Vec<usize> = jobs.iter().map(|&(w, _)| w.get(&model).len() / cols).collect();
            let total: usize = rows.iter().map(|r| r * count).sum();
            let input = self.upload(0, x)?;
            let output = self.scratch(1, total * 8)?;
            let batch = Batch::new(self.device.queue)?;
            let mut start = 0;
            for (&(weight, shift), &n_rows) in jobs.iter().zip(&rows) {
                self.product(&batch, weight.get(&model), (input, 0), (output, start * 8), cols, count, shift, Mode::Store)?;
                start += n_rows * count;
            }
            batch.finish()?;
            let values: &[i64] = self.download(1, total);
            let mut out = Vec::with_capacity(jobs.len());
            let mut start = 0;
            for n_rows in rows {
                out.push(values[start..start + n_rows * count].to_vec());
                start += n_rows * count;
            }
            Some(out)
        }

        /// Take over the state of every layer after `pos` positions.
        pub(crate) fn load(&mut self, states: &[LayerState], pos: usize) -> Option<()> {
            unsafe {
                self.release_layers();
                let (kv_rows, rows) = (self.model.kv_rows(), pos.max(16));
                for state in states {
                    let layer = match state {
                        LayerState::Attention { keys, vals } => {
                            let layer = Layer::Attention {
                                keys: self.device.buffer(rows * kv_rows * 4)?,
                                vals: self.device.buffer(rows * kv_rows * 4)?,
                                rows,
                            };
                            let Layer::Attention { keys: k, vals: v, .. } = &layer else { unreachable!() };
                            std::ptr::copy_nonoverlapping(keys.as_ptr(), contents(*k), pos * kv_rows);
                            std::ptr::copy_nonoverlapping(vals.as_ptr(), contents(*v), pos * kv_rows);
                            layer
                        }
                        LayerState::Delta { conv, memory } => {
                            let len = memory.iter().map(|m| m.len()).sum::<usize>();
                            let layer = Layer::Delta {
                                conv: [self.device.buffer(conv.len() * 4)?, self.device.buffer(conv.len() * 4)?],
                                memory: [self.device.buffer(len * 8)?, self.device.buffer(len * 8)?],
                            };
                            let Layer::Delta { conv: c, memory: mem } = &layer else { unreachable!() };
                            std::ptr::copy_nonoverlapping(conv.as_ptr(), contents(c[0]), conv.len());
                            // By column on the GPU.
                            let (kd, vd) = (self.model.lin_k_dim, self.model.lin_v_dim);
                            let gpu = std::slice::from_raw_parts_mut(contents::<i64>(mem[0]), len);
                            for (head, to) in memory.iter().zip(gpu.chunks_exact_mut(kd * vd)) {
                                for (i, row) in head.chunks_exact(vd).enumerate() {
                                    for (j, &v) in row.iter().enumerate() {
                                        to[j * kd + i] = v;
                                    }
                                }
                            }
                            layer
                        }
                    };
                    self.layers.push(layer);
                }
                self.flip = 0;
            }
            Some(())
        }

        /// Write the state of every layer after `pos` positions to `states`.
        pub(crate) fn save(&self, states: &mut [LayerState], pos: usize) {
            let (kv_rows, head) = (self.model.kv_rows(), self.model.lin_k_dim * self.model.lin_v_dim);
            unsafe {
                for (layer, state) in self.layers.iter().zip(states) {
                    *state = match layer {
                        Layer::Attention { keys, vals, .. } => {
                            let read = |b: Id| Arc::new(std::slice::from_raw_parts(contents::<i32>(b), pos * kv_rows).to_vec());
                            LayerState::Attention { keys: read(*keys), vals: read(*vals) }
                        }
                        Layer::Delta { conv, memory } => {
                            let conv_len = (self.model.conv_kernel - 1) * self.model.conv_dim();
                            let mem = std::slice::from_raw_parts(contents::<i64>(memory[self.flip]), self.model.lin_v_heads * head);
                            let (kd, vd) = (self.model.lin_k_dim, self.model.lin_v_dim);
                            // By row on the CPU.
                            let by_row = |h: &[i64]| Arc::new((0..kd * vd).map(|e| h[(e % vd) * kd + e / vd]).collect());
                            LayerState::Delta {
                                conv: std::slice::from_raw_parts(contents::<i32>(conv[self.flip]), conv_len).to_vec(),
                                memory: mem.chunks_exact(head).map(by_row).collect(),
                            }
                        }
                    };
                }
            }
        }

        unsafe fn release_layers(&mut self) {
            for layer in self.layers.drain(..) {
                match layer {
                    Layer::Attention { keys, vals, .. } => [keys, vals].into_iter().for_each(|b| release(b)),
                    Layer::Delta { conv, memory } => conv.into_iter().chain(memory).for_each(|b| release(b)),
                }
            }
        }

        /// Make room in the key/value caches for `rows` positions, keeping the first
        /// `pos`.
        unsafe fn reserve(&mut self, rows: usize, pos: usize) -> Option<()> {
            let kv_rows = self.model.kv_rows();
            let limit = self.model.seq_len.max(rows);
            for layer in &mut self.layers {
                if let Layer::Attention { keys, vals, rows: have } = layer {
                    if *have >= rows {
                        continue;
                    }
                    let new = rows.max(*have * 2).min(limit);
                    for buffer in [keys, vals] {
                        let grown = self.device.buffer(new * kv_rows * 4)?;
                        std::ptr::copy_nonoverlapping(contents::<i32>(*buffer), contents(grown), pos * kv_rows);
                        release(*buffer);
                        *buffer = grown;
                    }
                    *have = new;
                }
            }
            Some(())
        }

        /// The forward pass for `tokens` at positions `pos..`: the final normalised
        /// hidden states of every position and, if `want_logits`, the logits after the
        /// last one. `None` if the GPU fails; the state is then that before the call.
        pub(crate) fn forward(&mut self, tokens: &[u32], pos: usize, want_logits: bool) -> Option<(Vec<i32>, Vec<i32>)> {
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let result = self.run_forward(tokens, pos, want_logits);
                objc_autoreleasePoolPop(pool);
                result
            }
        }

        unsafe fn run_forward(&mut self, tokens: &[u32], pos: usize, want_logits: bool) -> Option<(Vec<i32>, Vec<i32>)> {
            use slot::*;
            let model = Arc::clone(&self.model);
            let m = &*model;
            let count = tokens.len();
            self.reserve(pos + count, pos)?;
            let mut shape = self.shape;
            shape.count = u32::try_from(count).ok()?;
            // Positions are numbered with 32 bits.
            u32::try_from(pos + count).ok()?;
            shape.pos = pos as u32;
            let (d, hd, vocab) = (m.dim, m.hidden_dim, m.vocab_size);
            let (q_rows, kv_rows, att_out) = (m.q_rows(), m.kv_rows(), m.att_out());
            let (heads, conv_dim, value_dim) = (m.lin_v_heads, m.conv_dim(), m.lin_v());
            // Attention scores, for as many positions per dispatch as fit.
            let per_position = m.n_heads * (pos + count) * 8;
            let chunk = (SCORES_MAX / per_position).clamp(1, count);

            let tok = self.upload(TOKENS, tokens)?;
            let x = self.scratch(X, count * d * 8)?;
            let xn = self.scratch(XN, count * d * 4)?;
            let q = self.scratch(Q, count * q_rows * 4)?;
            let k = self.scratch(K, count * kv_rows * 4)?;
            let v = self.scratch(V, count * kv_rows * 4)?;
            let scores = self.scratch(SCORES, chunk * per_position)?;
            let att = self.scratch(ATT, count * att_out * 4)?;
            let mixed = self.scratch(MIXED, count * conv_dim * 4)?;
            let qkv = self.scratch(QKV, count * conv_dim * 4)?;
            let z = self.scratch(Z, count * value_dim * 4)?;
            let b = self.scratch(B, count * heads * 8)?;
            let a = self.scratch(A, count * heads * 8)?;
            let key = self.scratch(KEY, count * m.lin_k() * 8)?;
            let query = self.scratch(QUERY, count * m.lin_k() * 8)?;
            let gates = self.scratch(GATES, count * heads * 16)?;
            let core = self.scratch(CORE, count * value_dim * 8)?;
            let head_out = self.scratch(HEADS, count * value_dim * 4)?;
            let gate = self.scratch(GATE, count * hd * 8)?;
            let up = self.scratch(UP, count * hd * 8)?;
            let hidden = self.scratch(HIDDEN, count * hd * 4)?;
            let out = self.scratch(OUT, count * d * 4)?;
            let logits = self.scratch(LOGITS, vocab * 4)?;

            let (flip, next) = (self.flip, 1 - self.flip);
            let groups = |n: usize| n.div_ceil(GROUP);
            let mut batch = Batch::new(self.device.queue)?;
            let emb = self.matrix(&m.tok_emb)?;
            shape.offset = emb.offset;
            let embed = match emb.encoding {
                Encoding::Packed => Kernel::EmbedPacked,
                Encoding::Wide => Kernel::EmbedWide,
                Encoding::Compact => Kernel::EmbedCompact,
            };
            // Wide and packed matrices are found through `shape.offset`.
            let first = if emb.encoding == Encoding::Compact { emb.parts[0] } else { (emb.parts[0].0, 0) };
            self.bind(&batch, emb, 1);
            self.op(&batch, embed, &shape, &[first, (tok, 0), (x, 0)], (groups(d), count));
            shape.offset = 0;
            for (l, (layer, state)) in m.layers.iter().zip(&self.layers).enumerate() {
                if l > 0 && count >= SPLIT_MIN {
                    batch.split()?;
                }
                batch.barrier();
                self.op(&batch, Kernel::RmsNorm, &shape, &[(x, 0), self.vector(&layer.norm1), (xn, 0)], (groups(d), count));
                batch.barrier();
                match (&layer.mixer, state) {
                    (Mixer::Attention(at), Layer::Attention { keys, vals, .. }) => {
                        let product = |w: &Tensor, output: Id, shift: u32, mode: Mode| {
                            self.product(&batch, w, (xn, 0), (output, 0), d, count, shift, mode)
                        };
                        product(&at.wq, q, 24, Mode::Saturate)?;
                        product(&at.wk, k, 24, Mode::Saturate)?;
                        product(&at.wv, v, 24, Mode::Saturate)?;
                        batch.barrier();
                        let buffers = [
                            (q, 0),
                            (k, 0),
                            (v, 0),
                            (*keys, 0),
                            (*vals, 0),
                            self.vector(&at.q_norm),
                            self.vector(&at.k_norm),
                            self.vector(&m.rope_cos),
                            self.vector(&m.rope_sin),
                        ];
                        self.op(&batch, Kernel::AttnPrep, &shape, &buffers, (m.n_heads + m.n_kv_heads, count));
                        for t0 in (0..count).step_by(chunk) {
                            // The chunks share the scores.
                            batch.barrier();
                            let mut part = shape;
                            part.t0 = t0 as u32;
                            let buffers = [(q, 0), (*keys, 0), (*vals, 0), (scores, 0), (att, 0)];
                            self.op(&batch, Kernel::Attention, &part, &buffers, (m.n_heads, chunk.min(count - t0)));
                        }
                        batch.barrier();
                        self.product(&batch, &at.wo, (att, 0), (x, 0), att_out, count, 12, Mode::Add)?;
                    }
                    (Mixer::Delta(g), Layer::Delta { conv, memory }) => {
                        let product = |w: &Tensor, output: Id, shift: u32, mode: Mode| {
                            self.product(&batch, w, (xn, 0), (output, 0), d, count, shift, mode)
                        };
                        product(&g.w_qkv, mixed, 24, Mode::Saturate)?;
                        product(&g.w_z, z, 24, Mode::Saturate)?;
                        product(&g.w_b, b, 14, Mode::Store)?;
                        product(&g.w_a, a, 14, Mode::Store)?;
                        batch.barrier();
                        let buffers = [(mixed, 0), self.vector(&g.conv), (conv[flip], 0), (conv[next], 0), (qkv, 0)];
                        self.op(&batch, Kernel::Conv, &shape, &buffers, (groups(conv_dim), count));
                        batch.barrier();
                        let buffers = [
                            (qkv, 0),
                            (b, 0),
                            (a, 0),
                            self.vector(&g.dt_bias),
                            self.vector(&g.a_exp),
                            (key, 0),
                            (query, 0),
                            (gates, 0),
                        ];
                        self.op(&batch, Kernel::DeltaPrep, &shape, &buffers, (m.lin_k_heads + 1, count));
                        batch.barrier();
                        let buffers =
                            [(memory[flip], 0), (memory[next], 0), (key, 0), (query, 0), (gates, 0), (qkv, 0), (core, 0)];
                        let columns = (heads * m.lin_v_dim).div_ceil(DELTA_COLUMNS);
                        self.op(&batch, Kernel::Delta, &shape, &buffers, (columns, 1));
                        batch.barrier();
                        let buffers = [(core, 0), (z, 0), self.vector(&g.gnorm), (head_out, 0)];
                        self.op(&batch, Kernel::HeadOutput, &shape, &buffers, (heads, count));
                        batch.barrier();
                        self.product(&batch, &g.w_out, (head_out, 0), (x, 0), value_dim, count, 12, Mode::Add)?;
                    }
                    _ => return None,
                }
                batch.barrier();
                self.op(&batch, Kernel::RmsNorm, &shape, &[(x, 0), self.vector(&layer.norm2), (xn, 0)], (groups(d), count));
                batch.barrier();
                self.product(&batch, &layer.w_gate, (xn, 0), (gate, 0), d, count, 24, Mode::Store)?;
                self.product(&batch, &layer.w_up, (xn, 0), (up, 0), d, count, 24, Mode::Store)?;
                batch.barrier();
                self.op(&batch, Kernel::Mlp, &shape, &[(gate, 0), (up, 0), (hidden, 0)], (groups(hd), count));
                batch.barrier();
                self.product(&batch, &layer.w_down, (hidden, 0), (x, 0), hd, count, 12, Mode::Add)?;
            }
            batch.barrier();
            self.op(&batch, Kernel::RmsNorm, &shape, &[(x, 0), self.vector(&m.final_norm), (out, 0)], (groups(d), count));
            batch.barrier();
            if want_logits {
                self.product(&batch, m.classifier(), (out, (count - 1) * d * 4), (logits, 0), d, 1, 24, Mode::Saturate)?;
            }
            batch.finish()?;
            if m.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta(_))) {
                self.flip = next;
            }
            let hidden = self.download::<i32>(OUT, count * d).to_vec();
            let logits = if want_logits { self.download::<i32>(LOGITS, vocab).to_vec() } else { Vec::new() };
            Some((hidden, logits))
        }
    }

    impl Drop for Gpu {
        fn drop(&mut self) {
            unsafe {
                self.release_layers();
                for &buffer in &self.owned {
                    release(buffer);
                }
                release(self.vectors);
                for &(buffer, _) in &self.scratch {
                    release(buffer);
                }
            }
        }
    }

    /// The integer primitives of the kernels against those of the CPU code, at the
    /// edges of their ranges and on random inputs.
    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::engine::rms_q30;
        use crate::fixed::*;

        const KERNEL: &str = r#"
kernel void primitives(const device long *in [[buffer(0)]], device long *out [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    const device long *v = in + 4 * i;
    device long *o = out + 24 * i;
    const wide a = wide{ulong(v[0]), ulong(v[1])}, b = wide{ulong(v[2]), ulong(v[3])};
    const long x = v[0], y = v[2];
    wide r = isqrt(a);
    o[0] = long(r.lo);
    o[1] = long(r.hi);
    r = is_zero(b) ? wide{0, 0} : sdiv(a, b);
    o[2] = long(r.lo);
    o[3] = long(r.hi);
    r = is_zero(b) ? wide{0, 0} : udiv(a, b);
    o[4] = long(r.lo);
    o[5] = long(r.hi);
    o[6] = exp_neg_q30(x);
    o[7] = exp_neg(x, 24);
    o[8] = sigmoid_q30(int(x));
    o[9] = sigmoid_q30_wide(x);
    o[10] = silu(int(x));
    o[11] = ln1p_q30(x);
    o[12] = softplus_q30(x);
    o[13] = clamp64(a);
    o[14] = sat32w(a);
    o[15] = round_wide(a, 24);
    o[16] = round_wide(a, 30);
    const uint n = uint(y) % 65536 + 1, eps = uint(v[3]) | 1;
    r = rms_q30(a, n, 32, eps);
    o[17] = long(r.lo);
    o[18] = long(r.hi);
    r = rms_q30(a, n, 20, eps);
    o[19] = long(r.lo);
    o[20] = long(r.hi);
    o[21] = sdiv64_32(x, uint(y) | 1);
    o[22] = sat_add(x, y);
    o[23] = sat_sub(x, y);
}
"#;

        fn expected(v: [i64; 4]) -> [i64; 24] {
            let wide = |lo: i64, hi: i64| ((hi as u128) << 64 | lo as u64 as u128) as i128;
            let split = |w: i128| [w as i64, (w >> 64) as i64];
            let (a, b, x, y) = (wide(v[0], v[1]), wide(v[2], v[3]), v[0], v[2]);
            let mut o = [0i64; 24];
            o[0..2].copy_from_slice(&split(isqrt_u128(a as u128) as i128));
            o[2..4].copy_from_slice(&split(if b == 0 { 0 } else { a.wrapping_div(b) }));
            o[4..6].copy_from_slice(&split(if b == 0 { 0 } else { ((a as u128) / (b as u128)) as i128 }));
            o[6] = exp_neg_q30(x);
            o[7] = exp_neg(x, 24);
            o[8] = sigmoid_q30(x as i32);
            o[9] = sigmoid_q30_wide(x);
            o[10] = silu(x as i32) as i64;
            o[11] = ln1p_q30(x);
            o[12] = softplus_q30(x);
            o[13] = clamp_i64(a);
            o[14] = saturate_wide(a) as i64;
            o[15] = rshift_round_wide(a, 24);
            o[16] = rshift_round_wide(a, 30);
            let (n, eps) = ((y as u32 % 65536 + 1) as usize, v[3] as u32 | 1);
            o[17..19].copy_from_slice(&split(rms_q30(a as u128, n, 32, eps)));
            o[19..21].copy_from_slice(&split(rms_q30(a as u128, n, 20, eps)));
            o[21] = x / (y as u32 | 1) as i64;
            o[22] = x.saturating_add(y);
            o[23] = x.saturating_sub(y);
            o
        }

        /// Values at the edges of the ranges the primitives distinguish.
        fn edges() -> Vec<i64> {
            let mut v = vec![0, 1, 2, 3, -1, -2, i64::MIN, i64::MIN + 1, i64::MAX, i64::MAX - 1, LN2_Q30, 3 * LN2_Q30];
            for bits in [16, 20, 24, 29, 30, 31, 32, 33, 35, 40, 52, 60, 62, 63] {
                let p = 1i64.wrapping_shl(bits);
                v.extend([p, p.wrapping_sub(1), p.wrapping_add(1), p.wrapping_neg(), p.wrapping_neg().wrapping_add(1)]);
            }
            v.extend([EXP_CUTOFF_Q30, EXP_CUTOFF_Q30 - 1, (EXP_CUTOFF_Q30 >> 6) - 1, i32::MIN as i64, i32::MAX as i64]);
            v
        }

        #[test]
        fn primitives_equal_cpu_primitives() {
            let Some(device) = Device::get() else {
                panic!("Metal should be available on macOS");
            };
            let mut rng = crate::sample::Rng::new(5);
            let mut random = || {
                let v = rng.next_u64() as i64;
                // Every magnitude is equally likely.
                v >> (rng.next_u64() % 64)
            };
            let edges = edges();
            let mut cases: Vec<[i64; 4]> = Vec::new();
            for &p in &edges {
                for &q in &edges {
                    cases.push([p, q >> 63, q, 0]);
                    cases.push([p, q, q, p]);
                    cases.push([q, p, p >> 63, q]);
                }
            }
            for _ in 0..200_000 {
                let case = [random(), random(), random(), random()];
                cases.push(case);
                // 128-bit values that are sign extensions of 64-bit ones.
                cases.push([case[0], case[0] >> 63, case[2], case[2] >> 63]);
            }
            // Words made of 32-bit digits at the limits of their range.
            let mut rng = crate::sample::Rng::new(6);
            let mut digit = || match rng.next_u64() % 7 {
                0 => 0,
                1 => 1,
                2 => u32::MAX,
                3 => u32::MAX - 1,
                4 => 1 << 31,
                5 => (1 << 31) - 1,
                _ => rng.next_u64() as u32,
            } as i64;
            for _ in 0..200_000 {
                let mut word = || digit() | (digit() << 32);
                cases.push([word(), word(), word(), word()]);
            }
            // Square roots around perfect squares, up to the largest 128-bit value.
            let mut rng = crate::sample::Rng::new(7);
            let mut roots = vec![0, 1, 2, 3, (1 << 16) - 1, 1 << 16, (1 << 32) - 1, 1 << 32, (1 << 63) - 1, 1 << 63, u64::MAX];
            roots.extend((0..100_000).map(|k| rng.next_u64() >> (k % 64)));
            for r in roots.into_iter().map(u128::from) {
                for n in [r * r, (r * r).wrapping_sub(1), r * r + r, r * r + 2 * r] {
                    cases.push([n as i64, (n >> 64) as i64, 1, 0]);
                }
            }
            unsafe {
                let pool = objc_autoreleasePoolPush();
                let source = format!("{SOURCE}{KERNEL}");
                let pipeline = compile(device.device, &source, &[(c"primitives", 64)]).unwrap()[0];
                let input = device.buffer(cases.len() * 32).unwrap();
                let output = device.buffer(cases.len() * 24 * 8).unwrap();
                std::ptr::copy_nonoverlapping(cases.as_ptr(), contents(input), cases.len());
                let batch = Batch::new(device.queue).unwrap();
                batch.buffer(input, 0, 0);
                batch.buffer(output, 0, 1);
                batch.dispatch(pipeline, (cases.len().div_ceil(64), 1), 64);
                batch.finish().unwrap();
                let got = std::slice::from_raw_parts(contents::<[i64; 24]>(output), cases.len());
                for (case, got) in cases.iter().zip(got) {
                    assert_eq!(*got, expected(*case), "inputs {case:?}");
                }
                [input, output, pipeline].into_iter().for_each(|b| release(b));
                objc_autoreleasePoolPop(pool);
            }
        }
    }
}
