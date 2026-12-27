#include "fattn-mma-f16.cuh"
#include "fattn.cuh"

void ggml_cuda_flash_attn_ext_mma_q8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_Q8_0 && dst->src[2]->type == GGML_TYPE_Q8_0);
    const int64_t n_queries = dst->src[0]->ne[1];
    if (n_queries <= 4) {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 4, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
    } else if (n_queries <= 8) {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 8, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16, 2, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(ctx, dst);
    }
#else
    GGML_UNUSED_VARS(ctx, dst);
    GGML_ABORT("Q8 MMA attention requires CUDA");
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}
