// Double-single (float2: hi + lo) GEMM kernels for PCA/TICA covariance and
// ManiProt Gram/pairwise distance matrices (CUDA).
// Ported 1:1 from src/analysis/shaders.metal.
// Compiled WITHOUT --use_fast_math so Knuth TwoSum / Dekker QuickTwoSum / fmaf TwoProd stay exact.

struct MatParams {
    unsigned int m;
    unsigned int d_rows;
    unsigned int d_cols;
    unsigned int symmetric;
};

static __device__ __forceinline__ float2 quick_two_sum(float a, float b) {
    float s = a + b;
    float e = b - (s - a);
    return make_float2(s, e);
}

static __device__ __forceinline__ float2 two_sum(float a, float b) {
    float s = a + b;
    float v = s - a;
    float e = (a - (s - v)) + (b - v);
    return make_float2(s, e);
}

static __device__ __forceinline__ float2 two_prod(float a, float b) {
    float p = a * b;
    float e = fmaf(a, b, -p);
    return make_float2(p, e);
}

static __device__ __forceinline__ float2 ds_add(float2 a, float2 b) {
    float2 s = two_sum(a.x, b.x);
    float2 t = two_sum(a.y, b.y);
    s.y += t.x;
    s = quick_two_sum(s.x, s.y);
    s.y += t.y;
    return quick_two_sum(s.x, s.y);
}

static __device__ __forceinline__ float2 ds_mul(float2 a, float2 b) {
    float2 p = two_prod(a.x, b.x);
    p.y += fmaf(a.x, b.y, a.y * b.x);
    return quick_two_sum(p.x, p.y);
}

static __device__ __forceinline__ float2 ds_fma(float2 acc, float2 a, float2 b) {
    return ds_add(acc, ds_mul(a, b));
}

extern "C" __global__ void cov_at_b_ds(
    const float2 *__restrict__ A,
    const float2 *__restrict__ B,
    float2       *__restrict__ C,
    MatParams p
) {
    if (p.symmetric != 0u && blockIdx.y > blockIdx.x) return;

    const unsigned int r = blockIdx.y * 16u + threadIdx.y;
    const unsigned int c = blockIdx.x * 16u + threadIdx.x;
    const bool valid = (r < p.d_rows && c < p.d_cols);

    __shared__ float2 As[16 * 17];
    __shared__ float2 Bs[16 * 17];

    float2 acc = make_float2(0.0f, 0.0f);

    for (unsigned int kt = 0u; kt < p.m; kt += 16u) {
        const unsigned int k_glob = kt + threadIdx.y;
        const unsigned int a_col = blockIdx.y * 16u + threadIdx.x;
        const unsigned int b_col = blockIdx.x * 16u + threadIdx.x;

        As[threadIdx.y * 17u + threadIdx.x] = (k_glob < p.m && a_col < p.d_rows)
            ? A[(unsigned long long)k_glob * (unsigned long long)p.d_rows + a_col]
            : make_float2(0.0f, 0.0f);
        Bs[threadIdx.y * 17u + threadIdx.x] = (k_glob < p.m && b_col < p.d_cols)
            ? B[(unsigned long long)k_glob * (unsigned long long)p.d_cols + b_col]
            : make_float2(0.0f, 0.0f);
        __syncthreads();

        if (valid) {
            const unsigned int rem = p.m - kt;
            const unsigned int k_lim = (rem < 16u) ? rem : 16u;
            for (unsigned int k = 0u; k < k_lim; ++k) {
                acc = ds_fma(acc, As[k * 17u + threadIdx.y], Bs[k * 17u + threadIdx.x]);
            }
        }
        __syncthreads();
    }

    if (valid) {
        C[(unsigned long long)r * (unsigned long long)p.d_cols + c] = acc;
        if (p.symmetric != 0u && r != c) {
            C[(unsigned long long)c * (unsigned long long)p.d_rows + r] = acc;
        }
    }
}

extern "C" __global__ void gram_x_xt_ds(
    const float2 *__restrict__ X,
    float2       *__restrict__ G,
    MatParams p
) {
    if (p.symmetric != 0u && blockIdx.y > blockIdx.x) return;

    const unsigned int r = blockIdx.y * 16u + threadIdx.y;
    const unsigned int c = blockIdx.x * 16u + threadIdx.x;
    const bool valid = (r < p.d_rows && c < p.d_cols);

    __shared__ float2 As[16 * 17];
    __shared__ float2 Bs[16 * 17];

    float2 acc = make_float2(0.0f, 0.0f);

    for (unsigned int kt = 0u; kt < p.m; kt += 16u) {
        const unsigned int k_glob = kt + threadIdx.x;
        const unsigned int a_row = blockIdx.y * 16u + threadIdx.y;
        const unsigned int b_row = blockIdx.x * 16u + threadIdx.y;

        As[threadIdx.y * 17u + threadIdx.x] = (a_row < p.d_rows && k_glob < p.m)
            ? X[(unsigned long long)a_row * (unsigned long long)p.m + k_glob]
            : make_float2(0.0f, 0.0f);
        Bs[threadIdx.y * 17u + threadIdx.x] = (b_row < p.d_cols && k_glob < p.m)
            ? X[(unsigned long long)b_row * (unsigned long long)p.m + k_glob]
            : make_float2(0.0f, 0.0f);
        __syncthreads();

        if (valid) {
            const unsigned int rem = p.m - kt;
            const unsigned int k_lim = (rem < 16u) ? rem : 16u;
            for (unsigned int k = 0u; k < k_lim; ++k) {
                acc = ds_fma(acc, As[threadIdx.y * 17u + k], Bs[threadIdx.x * 17u + k]);
            }
        }
        __syncthreads();
    }

    if (valid) {
        G[(unsigned long long)r * (unsigned long long)p.d_cols + c] = acc;
        if (p.symmetric != 0u && r != c) {
            G[(unsigned long long)c * (unsigned long long)p.d_rows + r] = acc;
        }
    }
}
