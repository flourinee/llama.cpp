#pragma once

#include "common-context.cuh"

bool ggml_cuda_mul_mat_fp8(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_tensor * weight_scale = nullptr);

void ggml_cuda_mul_mat_fp8_block(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_try_w4a16_sm75(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
