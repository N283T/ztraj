#include <metal_stdlib>

using namespace metal;

struct MatParams {
    uint m;         // Reduction dimension (T for cov, D for gram)
    uint d_rows;    // Output rows (D for cov, N for gram)
    uint d_cols;    // Output cols (D for cov, N for gram)
    uint symmetric; // 1 = skip lower-triangle threadgroups and mirror output
};

// ============================================================================
// Double-single (float2: hi + lo) arithmetic helpers (~48-bit mantissa).
// Requires MTLCompileOptions.fastMathEnabled = false so the compiler preserves
// error-free transformations (Knuth TwoSum, Dekker QuickTwoSum, FMA TwoProd).
// ============================================================================

inline float2 quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return float2(s, e);
}

inline float2 two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return float2(s, e);
}

inline float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fma(a, b, -p);
    return float2(p, e);
}

inline float2 ds_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x);
    float2 t = two_sum(a.y, b.y);
    s.y += t.x;
    s = quick_two_sum(s.x, s.y);
    s.y += t.y;
    return quick_two_sum(s.x, s.y);
}

inline float2 ds_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    p.y += fma(a.x, b.y, a.y * b.x);
    return quick_two_sum(p.x, p.y);
}

inline float2 ds_fma(float2 acc, float2 a, float2 b) {
    return ds_add(acc, ds_mul(a, b));
}

// ============================================================================
// Full double-single (float2 in -> float2 accum -> float2 out) GEMM kernels.
// Preserves near-FP64 precision (~1e-14 relative) so ill-conditioned TICA
// whitening (e.g. collinear CA pairwise distances at epsilon=1e-6) preserves
// exact numerical rank and never produces spurious eigenvalues > 1.
// Tile: 16x16 output per threadgroup (256 threads, 1x1 element per thread).
// ============================================================================

/// Computes C = A^T * B in double-single precision (caller scales in f64).
///   A: (m x d_rows) row-major float2
///   B: (m x d_cols) row-major float2
///   C: (d_rows x d_cols) row-major float2
kernel void cov_at_b_ds(
    device const float2 *A [[buffer(0)]],
    device const float2 *B [[buffer(1)]],
    device float2 *C [[buffer(2)]],
    constant MatParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    if (p.symmetric != 0 && tgid.y > tgid.x) return;

    const uint r = tgid.y * 16 + ltid.y;
    const uint c = tgid.x * 16 + ltid.x;
    const bool valid = (r < p.d_rows && c < p.d_cols);

    threadgroup float2 As[16 * 17];
    threadgroup float2 Bs[16 * 17];

    float2 acc = float2(0.0f, 0.0f);

    for (uint kt = 0; kt < p.m; kt += 16) {
        const uint k_glob = kt + ltid.y;
        const uint a_col = tgid.y * 16 + ltid.x;
        const uint b_col = tgid.x * 16 + ltid.x;

        As[ltid.y * 17 + ltid.x] = (k_glob < p.m && a_col < p.d_rows)
            ? A[k_glob * p.d_rows + a_col]
            : float2(0.0f, 0.0f);
        Bs[ltid.y * 17 + ltid.x] = (k_glob < p.m && b_col < p.d_cols)
            ? B[k_glob * p.d_cols + b_col]
            : float2(0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const uint k_lim = min(16u, p.m - kt);
            for (uint k = 0; k < k_lim; ++k) {
                acc = ds_fma(acc, As[k * 17 + ltid.y], Bs[k * 17 + ltid.x]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        C[r * p.d_cols + c] = acc;
        if (p.symmetric != 0 && r != c) {
            C[c * p.d_rows + r] = acc;
        }
    }
}

/// Computes G = X * X^T in double-single precision (symmetric Gram matrix).
///   X: (d_rows x m) row-major float2
///   G: (d_rows x d_rows) row-major float2
kernel void gram_x_xt_ds(
    device const float2 *X [[buffer(0)]],
    device float2 *G [[buffer(1)]],
    constant MatParams &p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    if (p.symmetric != 0 && tgid.y > tgid.x) return;

    const uint r = tgid.y * 16 + ltid.y;
    const uint c = tgid.x * 16 + ltid.x;
    const bool valid = (r < p.d_rows && c < p.d_cols);

    threadgroup float2 As[16 * 17];
    threadgroup float2 Bs[16 * 17];

    float2 acc = float2(0.0f, 0.0f);

    for (uint kt = 0; kt < p.m; kt += 16) {
        const uint k_glob = kt + ltid.x;
        const uint a_row = tgid.y * 16 + ltid.y;
        const uint b_row = tgid.x * 16 + ltid.y;

        As[ltid.y * 17 + ltid.x] = (a_row < p.d_rows && k_glob < p.m)
            ? X[a_row * p.m + k_glob]
            : float2(0.0f, 0.0f);
        Bs[ltid.y * 17 + ltid.x] = (b_row < p.d_cols && k_glob < p.m)
            ? X[b_row * p.m + k_glob]
            : float2(0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (valid) {
            const uint k_lim = min(16u, p.m - kt);
            for (uint k = 0; k < k_lim; ++k) {
                acc = ds_fma(acc, As[ltid.y * 17 + k], Bs[ltid.x * 17 + k]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (valid) {
        G[r * p.d_cols + c] = acc;
        if (p.symmetric != 0 && r != c) {
            G[c * p.d_rows + r] = acc;
        }
    }
}
