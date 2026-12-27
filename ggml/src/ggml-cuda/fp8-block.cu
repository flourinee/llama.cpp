#include "common-arch.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "fp8.cuh"
#include "mma.cuh"
#include "mmid.cuh"

namespace {
struct matrix {
    const char * data;
    int64_t      ne[4];
    size_t       nb[4];

    explicit matrix(const ggml_tensor * t) : data(t ? (const char *) t->data : nullptr) {
        for (int i = 0; i < 4; ++i) {
            ne[i] = t ? t->ne[i] : 0;
            nb[i] = t ? t->nb[i] : 0;
        }
    }

    template <typename T> __device__ T at(int64_t i, int64_t j, int64_t k, int64_t l = 0) const {
        return *(const T *) (data + i * nb[0] + j * nb[1] + k * nb[2] + l * nb[3]);
    }
};

template <typename X> __global__ void block_mv(matrix w, matrix x, matrix s, matrix ids, float * dst) {
    const int     lane      = threadIdx.x;
    const int64_t row_tiles = (w.ne[1] + blockDim.y - 1) / blockDim.y;
    const int64_t col       = blockIdx.x / row_tiles;
    const int     n         = (blockIdx.x % row_tiles) * blockDim.y + threadIdx.y;
    if (n >= w.ne[1]) {
        return;
    }
    const int64_t cols = ids.data ? ids.ne[0] : x.ne[1];
    const int64_t j = col % cols, t = col / cols % x.ne[2], b = col / (cols * x.ne[2]);
    const int64_t e     = ids.data ? ids.at<int32_t>(j, t, 0) : t / (x.ne[2] / w.ne[2]);
    const int64_t wb    = b / (x.ne[3] / w.ne[3]);
    float         total = 0;
    if (e >= 0 && e < w.ne[2]) {
        for (int k0 = 0; k0 < w.ne[0]; k0 += 128) {
            float part = 0;
            for (int k = k0 + lane; k < k0 + 128 && k < w.ne[0]; k += 32) {
                float a = __half2float(__float2half_rn(ggml_cuda_cast<float>(x.at<X>(k, j % x.ne[1], t, b))));
                part    = fmaf(ggml_cuda_f8_e4m3_to_fp32(w.at<uint8_t>(k, n, e, wb)), a, part);
            }
            total = fmaf(part, s.at<float>(k0 / 128, n / 128, e, wb), total);
        }
    }
    for (int delta = 16; delta; delta /= 2) {
        total += ggml_cuda_shfl_xor(total, delta, 32);
    }
    if (!lane) {
        dst[col * w.ne[1] + n] = total;
    }
}

template <ggml_type type>
static __device__ __forceinline__ float unpack_weight(const matrix & w, int k, int n, int e, int b) {
    const char * row = w.data + n * w.nb[1] + e * w.nb[2] + b * w.nb[3];
    if constexpr (type == GGML_TYPE_NVFP4) {
        const block_nvfp4 & block = ((const block_nvfp4 *) row)[k / QK_NVFP4];
        const int sub = (k % QK_NVFP4) / QK_NVFP4_SUB;
        const int q = block.qs[8 * sub + (k & 7)] >> ((k & 8) ? 4 : 0);
        return ggml_cuda_ue4m3_to_fp32(block.d[sub]) * kvalues_mxfp4[q & 15];
    } else if constexpr (type == GGML_TYPE_Q4_0) {
        const block_q4_0 & block = ((const block_q4_0 *) row)[k / QK4_0];
        const int q = block.qs[k & 15] >> ((k & 16) ? 4 : 0);
        return __half2float(block.d) * ((q & 15) - 8);
    } else if constexpr (type == GGML_TYPE_Q4_1) {
        const block_q4_1 & block = ((const block_q4_1 *) row)[k / QK4_1];
        const int q = block.qs[k & 15] >> ((k & 16) ? 4 : 0);
        const float2 dm = __half22float2(block.dm);
        return fmaf(dm.x, q & 15, dm.y);
    } else {
        return ggml_cuda_f8_e4m3_to_fp32(w.at<uint8_t>(k, n, e, b));
    }
}

template <typename X, ggml_type type>
__global__ void block_mm(matrix                            w,
                         matrix                            x,
                         matrix                            s,
                         float *                           dst,
                         const int *                       rows,
                         const ggml_cuda_mm_id_tile_spec * tiles,
                         int                               cols) {
#ifdef TURING_MMA_AVAILABLE
    using namespace ggml_cuda_mma;
    using A          = tile<16, 8, half2>;
    using B          = tile<8, 8, half2>;
    using C          = tile<16, 8, float>;
    const int  n0    = blockIdx.x * 16;
    const int  batch = blockIdx.z / x.ne[2], token = blockIdx.z % x.ne[2];
    const int  wb   = batch / (x.ne[3] / w.ne[3]);
    const auto spec = tiles ? tiles[blockIdx.y] :
                              ggml_cuda_mm_id_tile_spec{ int(token / (x.ne[2] / w.ne[2])), int(blockIdx.y) * 8,
                                                         min(int(blockIdx.y) * 8 + 8, cols), 0 };
    if (spec.col_high <= spec.col_low) {
        return;
    }
    C acc{};
    for (int k0 = 0; k0 < w.ne[0]; k0 += 128) {
        C partial{};
        for (int k = k0; k < k0 + 128 && k < w.ne[0]; k += 16) {
            A a;
            B b;
            for (int l = 0; l < A::ne; ++l) {
                const int n = n0 + A::get_i(l), p = k + 2 * A::get_j(l);
                float     lo = 0, hi = 0;
                if (n < w.ne[1] && p < w.ne[0]) {
                    lo = unpack_weight<type>(w, p, n, spec.expert, wb);
                    if (p + 1 < w.ne[0]) {
                        hi = unpack_weight<type>(w, p + 1, n, spec.expert, wb);
                    }
                }
                a.x[l] = __floats2half2_rn(lo, hi);
            }
            for (int l = 0; l < B::ne; ++l) {
                const int j = spec.col_low + B::get_i(l), p = k + 2 * B::get_j(l);
                float     lo = 0, hi = 0;
                if (j < spec.col_high && p < w.ne[0]) {
                    const int d  = rows ? rows[j] : j;
                    const int xc = d % cols % x.ne[1], xt = rows ? d / cols : token;
                    lo = ggml_cuda_cast<float>(x.at<X>(p, xc, xt, batch));
                    if (p + 1 < w.ne[0]) {
                        hi = ggml_cuda_cast<float>(x.at<X>(p + 1, xc, xt, batch));
                    }
                }
                b.x[l] = __floats2half2_rn(lo, hi);
            }
            mma(partial, a, b);
        }
        const float scale = type == GGML_TYPE_F8_E4M3 ? s.at<float>(k0 / 128, n0 / 128, spec.expert, wb) : 1.0f;
        for (int l = 0; l < C::ne; ++l) {
            acc.x[l] = fmaf(partial.x[l], scale, acc.x[l]);
        }
    }
    for (int l = 0; l < C::ne; ++l) {
        const int n = n0 + C::get_i(l), j = spec.col_low + C::get_j(l);
        if (j < spec.col_high && n < w.ne[1]) {
            const int64_t d      = rows ? rows[j] : (int64_t) blockIdx.z * cols + j;
            float value = acc.x[l];
            if constexpr (type == GGML_TYPE_NVFP4) {
                value *= s.at<float>(s.ne[0] == 1 ? 0 : spec.expert, 0, 0);
            }
            dst[d * w.ne[1] + n] = value;
        }
    }
#else
    NO_DEVICE_CODE;
#endif
}

template <typename X, ggml_type type = GGML_TYPE_F8_E4M3>
void launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const bool block = type == GGML_TYPE_F8_E4M3;
    const matrix w(dst->src[0]), x(dst->src[1]), s(block ? dst->src[2] : ggml_get_src_scale(dst, 0));
    const matrix ids(block ? dst->src[3] : (dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr));
    const int        cols   = ids.data ? ids.ne[0] : x.ne[1];
    const int64_t    rows   = (int64_t) cols * x.ne[2] * x.ne[3];
    auto             stream = ctx.stream();
    const int        cc     = ggml_cuda_info().devices[ctx.device].cc;
    // Benchmark override: 0 forces the reference kernel, 1 permits MMA for small batches too.
    static const int policy = [] {
        const char * value = getenv("GGML_CUDA_FP8_BLOCK_MMA");
        return value ? atoi(value) : -1;
    }();
    // Routed MMA needs several columns per expert to amortize grouping and fill its tiles.
    const int  dense_min_cols = w.ne[1] >= w.ne[0] ? 8 : 128;
    const bool small          = ids.data ? x.ne[2] < 16 || rows < 4 * w.ne[2] : cols < dense_min_cols;
    const bool grid_ok = ids.data ? cols < 1024 && x.ne[2] < (1 << 22) && ids.nb[0] == sizeof(int32_t) && ggml_cuda_mm_ids_n_tiles(w.ne[2], rows, 8) <= 65535 :
                                    (cols + 7) / 8 <= 65535 && x.ne[2] * x.ne[3] <= 65535;
    if (block && (!turing_mma_available(cc) || !grid_ok || policy == 0 || (small && policy < 0))) {
        block_mv<X><<<((w.ne[1] + 3) / 4) * rows, dim3(32, 4), 0, stream>>>(w, x, s, ids, (float *) dst->data);
        return;
    }
    const int                                       nt = ggml_cuda_mm_ids_n_tiles(w.ne[2], rows, 8);
    ggml_cuda_pool_alloc<int>                       src(ctx.pool()), sorted(ctx.pool());
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool());
    if (ids.data) {
        src.alloc(rows);
        sorted.alloc(rows);
        tiles.alloc(nt);
        ggml_cuda_launch_mm_ids_helper((const int *) ids.data, src.get(), sorted.get(), tiles.get(), w.ne[2], x.ne[2],
                                       cols, x.ne[1], 8, ids.nb[1] / sizeof(int32_t), x.ne[1], false,
                                       dst->data, dst->ne[0], dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->type, stream);
    }
    const dim3 grid((w.ne[1] + 15) / 16, ids.data ? nt : (cols + 7) / 8, ids.data ? 1 : x.ne[2] * x.ne[3]);
    block_mm<X, type><<<grid, 32, 0, stream>>>(w, x, s, (float *) dst->data, sorted.get(), tiles.get(), cols);
}
}  // namespace

bool ggml_cuda_try_w4a16_sm75(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_CUDA_SM75_W4A16");
        return value && strcmp(value, "1") == 0;
    }();
    if (!enabled || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_TURING ||
            !turing_mma_available(GGML_CUDA_CC_TURING)) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    const ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    if ((w->type != GGML_TYPE_NVFP4 && w->type != GGML_TYPE_Q4_0 && w->type != GGML_TYPE_Q4_1) || !ggml_is_contiguous(w) ||
            x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) ||
            x->ne[3] != 1 || w->ne[3] != 1 || w->ne[0] > INT_MAX - 128 || w->ne[1] > INT_MAX - 16 ||
            ggml_prec_get_src(dst, 1) == GGML_PREC_F32 || ggml_prec_get_src(dst, 1) == GGML_PREC_BF16) {
        return false;
    }
    if (ids) {
        if (ids->ne[0] >= 1024 || !ggml_is_contiguous(ids) || x->ne[2] >= (1 << 22) ||
                ggml_cuda_mm_ids_n_tiles(w->ne[2], ggml_nelements(ids), 8) > 65535) {
            return false;
        }
    } else if (x->ne[2] != 1 || w->ne[2] != 1 || x->ne[1] > 65535 * 8) {
        return false;
    }
    if (w->type == GGML_TYPE_NVFP4) {
        if (!scale || !ggml_is_vector(scale) || (scale->ne[0] != 1 && scale->ne[0] != w->ne[2])) {
            return false;
        }
        launch<float, GGML_TYPE_NVFP4>(ctx, dst);
    } else {
        if (scale) {
            return false;
        }
        if (w->type == GGML_TYPE_Q4_1) {
            launch<float, GGML_TYPE_Q4_1>(ctx, dst);
        } else {
            launch<float, GGML_TYPE_Q4_0>(ctx, dst);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void ggml_cuda_mul_mat_fp8_block(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_F32:
            launch<float>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            launch<half>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            launch<nv_bfloat16>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported FP8 block matmul activation");
    }
    CUDA_CHECK(cudaGetLastError());
}
