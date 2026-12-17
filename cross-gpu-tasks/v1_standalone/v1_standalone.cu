// Standalone copy of vLLM 0.34.0's fused RMSNorm + dynamic per-token quant kernel (V1),
// used by the V1-fix and FP8 studies so that every GPU times the SAME code, whatever vLLM is installed.
//
// Source: vllm v0.34.0
//   csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu
//     (rms_norm_dynamic_per_token_quant_kernel -> rms_norm_dynamic_per_token_quant_vec)
//   csrc/quantization/fused_kernels/layernorm_utils.cuh   (namespace vllm::vectorized)
//   csrc/quantization/fused_kernels/quant_conversions.cuh (ScaledQuant)
//   csrc/quantization/utils.cuh                           (quant_type_max, min_scaling_factor)
// Only the vectorized per-token path is copied (it is the one vLLM runs when hidden_size % 4 == 0,
// i.e. for every shape we benchmark). The per-block (group) path is not used here.
//
// Two template knobs turn the copy into the V1-fix ablation. With BLOCK=1024, VEC=4 the kernel is
// line-for-line vLLM's (same three passes, same cub::BlockReduce<float, 1024>, same __syncthreads,
// same 8-byte BF16 loads, same launch: grid = num_tokens, block = min(hidden_size, 1024)).
//   BLOCK : max threads per block. 1024 = vLLM. 256 = "smaller thread groups" fix
//           (cub::BlockReduce is sized to match, block = min(hidden_size, 256)).
//   VEC   : elements per vector access. 4 = vLLM (8 B per BF16 load). 8 = "bigger memory reads"
//           fix (16 B per BF16 load, 8 B per INT8/FP8 store).
// OUT type: int8 (V1 as benchmarked) or FP8 e4m3fn (vLLM's fused FP8 path). As in vLLM, INT8
// multiplies by 1/scale, FP8 divides by the scale, and FP8 uses the software c10 conversion
// (VLLM_FP8_CVT_X2 is only enabled for sm_100+, so on sm_86/sm_89 vLLM takes the same path).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/util/BFloat16.h>
#include <c10/util/Half.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cub/cub.cuh>
#include <cfloat>
#include <limits>
#include <type_traits>

// csrc/cub_helpers.h
#if CUB_VERSION >= 200800
  #include <cuda/functional>
  #include <cuda/std/functional>
using CubAddOp = cuda::std::plus<>;
using CubMaxOp = cuda::maximum<>;
#else
using CubAddOp = cub::Sum;
using CubMaxOp = cub::Max;
#endif

namespace v1s {

using fp8_t = c10::Float8_e4m3fn;

// csrc/quantization/vectorization.cuh (vec4_t / q8x4_t generalised to N)
template <typename scalar_t, int N>
struct __align__(N * sizeof(scalar_t)) vec_n_t {
  scalar_t val[N];
};
template <typename quant_t, int N>
struct __align__(N * sizeof(quant_t)) q8_n_t {
  quant_t val[N];
};

// csrc/quantization/utils.cuh
template <typename Q> struct qlimits;
template <> struct qlimits<int8_t> {
  static constexpr float max = 127.0f;
  __device__ static float min_scale() { return FLT_EPSILON; }  // numeric_limits<float>::epsilon()
};
template <> struct qlimits<fp8_t> {
  static constexpr float max = 448.0f;                          // numeric_limits<e4m3fn>::max()
  __device__ static float min_scale() { return 1.0f / (448.0f * 512.0f); }
};

// csrc/quantization/fused_kernels/quant_conversions.cuh
static __device__ __forceinline__ int8_t float_to_int8_rn(float const x) {
  uint32_t dst;
  asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(x));
  return reinterpret_cast<const int8_t&>(dst);
}
static __device__ __forceinline__ fp8_t float_to_fp8(float const x) {
  float const r = fmax(-qlimits<fp8_t>::max, fmin(x, qlimits<fp8_t>::max));
  return static_cast<fp8_t>(r);
}
template <typename Q, bool is_scale_inverted>
static __device__ __forceinline__ Q quant_fn(float const x, float const scale) {
  if constexpr (std::is_same_v<Q, int8_t>) {
    return is_scale_inverted ? float_to_int8_rn(x * scale) : float_to_int8_rn(x / scale);
  } else {
    return is_scale_inverted ? float_to_fp8(x * scale) : float_to_fp8(x / scale);
  }
}

// ---- pass 1: 1/rms (vllm::vectorized::compute_rms) ---------------------------------------------
template <typename scalar_t, int BLOCK, int VEC, bool has_residual>
__device__ void compute_rms(float* rms, scalar_t const* __restrict__ input, int32_t const hidden_size,
                            int32_t const input_stride, float const epsilon,
                            scalar_t const* __restrict__ residual) {
  using vec_t = vec_n_t<scalar_t, VEC>;
  int64_t const input_token_offset = blockIdx.x * static_cast<int64_t>(input_stride);
  int64_t const token_offset = blockIdx.x * static_cast<int64_t>(hidden_size);
  vec_t const* vec_input = reinterpret_cast<vec_t const*>(&input[input_token_offset]);
  vec_t const* vec_residual = nullptr;
  if constexpr (has_residual) vec_residual = reinterpret_cast<vec_t const*>(&residual[token_offset]);

  float ss = 0.0f;
  int32_t const num_vec_elems = hidden_size / VEC;
#pragma unroll 4
  for (auto i = threadIdx.x; i < num_vec_elems; i += blockDim.x) {
    vec_t in = vec_input[i];
    float x[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) x[j] = static_cast<float>(in.val[j]);
    if constexpr (has_residual) {
      vec_t r = vec_residual[i];
#pragma unroll
      for (int j = 0; j < VEC; ++j) x[j] += static_cast<float>(r.val[j]);
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j) ss += x[j] * x[j];
  }

  using BlockReduce = cub::BlockReduce<float, BLOCK>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  ss = BlockReduce(reduceStore).Reduce(ss, CubAddOp{}, blockDim.x);

  __shared__ float s_rms;
  if (threadIdx.x == 0) s_rms = rsqrtf(ss / hidden_size + epsilon);
  __syncthreads();
  *rms = s_rms;
}

// ---- pass 2: per-token scale (vllm::vectorized::compute_dynamic_per_token_scales, group_size=0) --
template <typename scalar_t, typename scalar_out_t, int BLOCK, int VEC, bool has_residual>
__device__ void compute_dynamic_per_token_scales(float* __restrict__ token_scale,
                                                 float* __restrict__ all_token_scales,
                                                 scalar_t const* __restrict__ input,
                                                 scalar_t const* __restrict__ weight, float const rms,
                                                 int32_t const hidden_size, int32_t const input_stride,
                                                 scalar_t const* __restrict__ residual) {
  using vec_t = vec_n_t<scalar_t, VEC>;
  float block_absmax_val_maybe = 0.0f;
  int64_t const input_token_offset = blockIdx.x * static_cast<int64_t>(input_stride);
  int64_t const token_offset = blockIdx.x * static_cast<int64_t>(hidden_size);
  vec_t const* vec_input = reinterpret_cast<vec_t const*>(&input[input_token_offset]);
  vec_t const* vec_weight = reinterpret_cast<vec_t const*>(weight);
  vec_t const* vec_residual = nullptr;
  if constexpr (has_residual) vec_residual = reinterpret_cast<vec_t const*>(&residual[token_offset]);

  int32_t const num_vec_elems = hidden_size / VEC;
#pragma unroll 4
  for (auto i = threadIdx.x; i < num_vec_elems; i += blockDim.x) {
    vec_t in = vec_input[i];
    vec_t const w = vec_weight[i];
    float x[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) x[j] = static_cast<float>(in.val[j]);
    if constexpr (has_residual) {
      vec_t r = vec_residual[i];
#pragma unroll
      for (int j = 0; j < VEC; ++j) x[j] += static_cast<float>(r.val[j]);
    }
#pragma unroll
    for (int j = 0; j < VEC; ++j)
      block_absmax_val_maybe =
          fmaxf(block_absmax_val_maybe, fabs(static_cast<scalar_t>(x[j] * rms) * w.val[j]));
  }

  using BlockReduce = cub::BlockReduce<float, BLOCK>;
  __shared__ typename BlockReduce::TempStorage reduceStore;
  block_absmax_val_maybe =
      BlockReduce(reduceStore).Reduce(block_absmax_val_maybe, CubMaxOp{}, blockDim.x);

  __shared__ float s_token_scale;
  if (threadIdx.x == 0) {
    float scale = block_absmax_val_maybe;  // scale_ub is always nullptr here (as in our benchmark)
    scale = max(scale / qlimits<scalar_out_t>::max, qlimits<scalar_out_t>::min_scale());
    s_token_scale = scale;
    all_token_scales[blockIdx.x] = scale;
  }
  __syncthreads();
  *token_scale = s_token_scale;
}

// ---- pass 3: normalize, update residual, quantize (vllm::vectorized::norm_and_quant) ---------------
template <typename scalar_t, typename scalar_out_t, bool is_scale_inverted, int VEC, bool has_residual>
__device__ void norm_and_quant(scalar_out_t* __restrict__ output, scalar_t const* __restrict__ input,
                               scalar_t const* __restrict__ weight, float const rms, float const scale,
                               int32_t const hidden_size, int32_t const input_stride,
                               scalar_t* __restrict__ residual) {
  using vec_t = vec_n_t<scalar_t, VEC>;
  using qvec_t = q8_n_t<scalar_out_t, VEC>;
  int64_t const input_token_offset = blockIdx.x * static_cast<int64_t>(input_stride);
  int64_t const token_offset = blockIdx.x * static_cast<int64_t>(hidden_size);
  vec_t const* vec_input = reinterpret_cast<vec_t const*>(&input[input_token_offset]);
  vec_t const* vec_weight = reinterpret_cast<vec_t const*>(weight);
  qvec_t* vec_output = reinterpret_cast<qvec_t*>(&output[token_offset]);
  vec_t* vec_residual = nullptr;
  if constexpr (has_residual) vec_residual = reinterpret_cast<vec_t*>(&residual[token_offset]);

  int32_t const num_vec_elems = hidden_size / VEC;
#pragma unroll 4
  for (auto i = threadIdx.x; i < num_vec_elems; i += blockDim.x) {
    vec_t const in = vec_input[i];
    vec_t const w = vec_weight[i];
    float x[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) x[j] = static_cast<float>(in.val[j]);
    if constexpr (has_residual) {
      vec_t r = vec_residual[i];
#pragma unroll
      for (int j = 0; j < VEC; ++j) x[j] += static_cast<float>(r.val[j]);
#pragma unroll
      for (int j = 0; j < VEC; ++j) r.val[j] = static_cast<scalar_t>(x[j]);
      vec_residual[i] = r;  // update residual in place (vLLM semantics)
    }
    qvec_t out;
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float const y = static_cast<scalar_t>(x[j] * rms) * w.val[j];
      out.val[j] = quant_fn<scalar_out_t, is_scale_inverted>(y, scale);
    }
    vec_output[i] = out;
  }
}

// ---- kernel (rms_norm_dynamic_per_token_quant_kernel, vectorized branch) -------------------------
template <typename scalar_t, typename scalar_out_t, int BLOCK, int VEC, bool has_residual>
__global__ void rms_norm_dynamic_per_token_quant_kernel(scalar_out_t* __restrict__ out,
                                                        float* __restrict__ scales,
                                                        scalar_t const* __restrict__ input,
                                                        scalar_t const* __restrict__ weight,
                                                        float const var_epsilon, int32_t const hidden_size,
                                                        int32_t const input_stride,
                                                        scalar_t* __restrict__ residual) {
  float rms = 0.0f;
  float token_scale = 0.0f;
  compute_rms<scalar_t, BLOCK, VEC, has_residual>(&rms, input, hidden_size, input_stride, var_epsilon,
                                                  residual);
  compute_dynamic_per_token_scales<scalar_t, scalar_out_t, BLOCK, VEC, has_residual>(
      &token_scale, scales, input, weight, rms, hidden_size, input_stride, residual);
  if constexpr (std::is_same_v<scalar_out_t, int8_t>) {
    token_scale = 1.0f / token_scale;
    norm_and_quant<scalar_t, scalar_out_t, true, VEC, has_residual>(out, input, weight, rms, token_scale,
                                                                    hidden_size, input_stride, residual);
  } else {
    // FP8: do not invert the scale (exact match with FBGemm), as in vLLM
    norm_and_quant<scalar_t, scalar_out_t, false, VEC, has_residual>(out, input, weight, rms, token_scale,
                                                                     hidden_size, input_stride, residual);
  }
}

template <typename scalar_t, typename scalar_out_t, int BLOCK, int VEC, bool has_residual>
void launch(torch::Tensor& out, torch::Tensor const& input, torch::Tensor const& weight,
            torch::Tensor& scales, double eps, torch::Tensor* residual) {
  int32_t const hidden_size = input.size(-1);
  int32_t const input_stride = input.view({-1, hidden_size}).stride(0);
  int64_t const num_tokens = input.numel() / hidden_size;
  dim3 grid(num_tokens);
  dim3 block(std::min<int32_t>(hidden_size, BLOCK));  // vLLM: min(hidden_size, 1024)
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  rms_norm_dynamic_per_token_quant_kernel<scalar_t, scalar_out_t, BLOCK, VEC, has_residual>
      <<<grid, block, 0, stream>>>(
          reinterpret_cast<scalar_out_t*>(out.data_ptr()), scales.data_ptr<float>(),
          reinterpret_cast<scalar_t const*>(input.data_ptr()),
          reinterpret_cast<scalar_t const*>(weight.data_ptr()), static_cast<float>(eps), hidden_size,
          input_stride, residual ? reinterpret_cast<scalar_t*>(residual->data_ptr()) : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t, typename scalar_out_t, int BLOCK, int VEC>
void dispatch_res(torch::Tensor& out, torch::Tensor const& input, torch::Tensor const& weight,
                  torch::Tensor& scales, double eps, c10::optional<torch::Tensor>& residual) {
  if (residual.has_value())
    launch<scalar_t, scalar_out_t, BLOCK, VEC, true>(out, input, weight, scales, eps, &residual.value());
  else
    launch<scalar_t, scalar_out_t, BLOCK, VEC, false>(out, input, weight, scales, eps, nullptr);
}

template <typename scalar_t, typename scalar_out_t>
void dispatch_cfg(torch::Tensor& out, torch::Tensor const& input, torch::Tensor const& weight,
                  torch::Tensor& scales, double eps, c10::optional<torch::Tensor>& residual, int64_t block,
                  int64_t vec) {
  if (block == 1024 && vec == 4) dispatch_res<scalar_t, scalar_out_t, 1024, 4>(out, input, weight, scales, eps, residual);
  else if (block == 256 && vec == 4) dispatch_res<scalar_t, scalar_out_t, 256, 4>(out, input, weight, scales, eps, residual);
  else if (block == 1024 && vec == 8) dispatch_res<scalar_t, scalar_out_t, 1024, 8>(out, input, weight, scales, eps, residual);
  else if (block == 256 && vec == 8) dispatch_res<scalar_t, scalar_out_t, 256, 8>(out, input, weight, scales, eps, residual);
  else TORCH_CHECK(false, "unsupported (block, vec) = (", block, ", ", vec, "); use block 1024|256, vec 4|8");
}

template <typename scalar_t>
void dispatch_out(torch::Tensor& out, torch::Tensor const& input, torch::Tensor const& weight,
                  torch::Tensor& scales, double eps, c10::optional<torch::Tensor>& residual, int64_t block,
                  int64_t vec) {
  if (out.scalar_type() == at::ScalarType::Char)
    dispatch_cfg<scalar_t, int8_t>(out, input, weight, scales, eps, residual, block, vec);
  else if (out.scalar_type() == at::ScalarType::Float8_e4m3fn)
    dispatch_cfg<scalar_t, fp8_t>(out, input, weight, scales, eps, residual, block, vec);
  else
    TORCH_CHECK(false, "out must be int8 or float8_e4m3fn");
}

}  // namespace v1s

// out: int8 or float8_e4m3fn [T, H]; input, weight (and residual) bf16/fp16; scales fp32 [T] or [T, 1].
// residual (if given) is updated in place to input + residual, as in vLLM.
void rms_norm_dynamic_per_token_quant(torch::Tensor out, torch::Tensor input, torch::Tensor weight,
                                      torch::Tensor scales, double eps, c10::optional<torch::Tensor> residual,
                                      int64_t block, int64_t vec) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && weight.is_cuda() && scales.is_cuda());
  TORCH_CHECK(out.is_contiguous(), "out must be contiguous");
  TORCH_CHECK(input.stride(-1) == 1, "input must be contiguous in the last dimension");
  TORCH_CHECK(weight.scalar_type() == input.scalar_type());
  TORCH_CHECK(scales.scalar_type() == at::ScalarType::Float);
  int64_t const H = input.size(-1);
  int64_t const stride = input.view({-1, H}).stride(0);
  // vLLM only vectorizes when hidden_size % 4 == 0; this copy contains only the vectorized path.
  TORCH_CHECK(H % vec == 0 && stride % vec == 0, "hidden size and row stride must be multiples of vec=", vec);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % (vec * input.element_size()) == 0,
              "input not aligned for vec=", vec);
  if (residual.has_value()) {
    TORCH_CHECK(residual->scalar_type() == input.scalar_type() && residual->is_contiguous());
  }
  const c10::cuda::OptionalCUDAGuard guard(device_of(input));
  if (input.scalar_type() == at::ScalarType::BFloat16)
    v1s::dispatch_out<c10::BFloat16>(out, input, weight, scales, eps, residual, block, vec);
  else if (input.scalar_type() == at::ScalarType::Half)
    v1s::dispatch_out<c10::Half>(out, input, weight, scales, eps, residual, block, vec);
  else
    TORCH_CHECK(false, "input must be bf16 or fp16");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_norm_dynamic_per_token_quant", &rms_norm_dynamic_per_token_quant,
        "vLLM 0.34 fused RMSNorm + dynamic per-token quant (standalone copy, block/vec configurable)",
        py::arg("out"), py::arg("input"), py::arg("weight"), py::arg("scales"), py::arg("eps"),
        py::arg("residual") = py::none(), py::arg("block") = 1024, py::arg("vec") = 4);
}
