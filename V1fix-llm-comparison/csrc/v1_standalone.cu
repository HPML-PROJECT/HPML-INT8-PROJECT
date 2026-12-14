// Standalone copy of the structure of vLLM's fused RMSNorm (+residual add) + dynamic per-token
// quantization kernel ("V1", op rms_norm_dynamic_per_token_quant), for WS7 (INT8 output, issue #30)
// and the FP8-output version (issue #31).  No vLLM rebuild needed: built with torch.utils.cpp_extension.
//
// ---------------------------------------------------------------------------------------------
// PROVENANCE -- READ THIS
//   The unchanged-V1 configuration ("orig") reproduces the properties the WS2 profile found in
//   vLLM's kernel and that vLLM PR #61753 / #62514 describe:
//     * one thread block per token, fixed block = min(hidden_size, 1024) threads
//     * THREE passes over the row (RMS, absmax/scale, normalize+quantize), each re-reading
//       input/residual/weight from global memory
//     * block-wide reductions (cub::BlockReduce) for the sum of squares and for the absmax,
//       each followed by a __syncthreads() that broadcasts the result through shared memory
//     * 8-byte (4 x 16-bit) vector loads
//   It was written from that description and is NOT a line-for-line copy of vLLM's
//   csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu. Its per-element
//   arithmetic, quantization and reduction calls were then matched to vLLM v0.34.0's (listed
//   below). bench_v1_fix.py times the installed vLLM V1 as a FIDELITY CHECK (never as a baseline
//   for the fix): the unchanged copy is only a valid stand-in if it takes about as long as the
//   installed kernel. If it does not, replace rms_quant_kernel with the verbatim vLLM kernel and
//   keep the THREADS / VEC template parameters.
//
//   Differences from vLLM's source that remain:
//     * one kernel function with one shared reduction buffer, where vLLM has three device
//       functions (compute_rms, compute_dynamic_per_token_scales, norm_and_quant)
//     * activation values are converted with the CUDA bf16/fp16 intrinsics, vLLM uses the
//       c10::BFloat16 / c10::Half types (which call the same intrinsics in CUDA code)
//     * the row loops have no `#pragma unroll 4` (at the benchmarked sizes, H <= 4096, a thread
//       runs at most 4 iterations of them)
// ---------------------------------------------------------------------------------------------
//
// The two fixes under test (each one changes exactly one template parameter):
//   THREADS : 1024 (unchanged V1)  ->  256
//   VEC     : 4 elements = 8 B per load (unchanged V1)  ->  8 elements = 16 B per load
// Everything else (3-pass structure, cub reductions, math, 4-byte output stores) is identical.
// The kernel is deliberately NOT optimized beyond these two knobs: the unchanged configuration has
// to do the same work as vLLM's kernel, or the comparison with the fixed ones means nothing.
//
// Per-element arithmetic follows vLLM, because it sets how many instructions the kernel executes:
//   * fp32 math; with residual, x = input + residual is summed in fp32 and that fp32 sum is used for
//     the norm (the stored residual is the sum rounded to the activation dtype)
//   * y = dtype(dtype(x * rstd) * weight): the normalized value is rounded to the activation dtype
//     before the weight multiply and the product is rounded to it again (vLLM multiplies two
//     activation-dtype values). These are also the rounding points of the shared FP32 reference.
//   * scale = max(absmax / QMAX, MIN_SCALE), MIN_SCALE = FLT_EPSILON (INT8) or 1 / (448 * 512) (FP8)
//   * INT8: q = cvt.rni.sat.s8.f32(y * (1 / scale)): one division per thread, not per element, and
//     one instruction that rounds to nearest even and saturates to [-128, 127]
//   * FP8 : q = e4m3(clamp(y / scale)), a division per element and PyTorch's software conversion
//     (c10::Float8_e4m3fn), which is what vLLM's fused kernel runs on sm_86 / sm_89
//   * block reductions: cub::BlockReduce<float, THREADS>::Reduce(value, op, blockDim.x)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cub/cub.cuh>
#include <cfloat>
#include <cstdint>
#include <string>

namespace v1sa {

struct BF16Tag {};
struct FP16Tag {};

__device__ __forceinline__ float u2f(BF16Tag, uint16_t u) { return __bfloat162float(__ushort_as_bfloat16(u)); }
__device__ __forceinline__ float u2f(FP16Tag, uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ uint16_t f2u(BF16Tag, float f) { return __bfloat16_as_ushort(__float2bfloat16_rn(f)); }
__device__ __forceinline__ uint16_t f2u(FP16Tag, float f) { return __half_as_ushort(__float2half_rn(f)); }

// Round an fp32 value to the activation dtype and widen it back (one rounding point).
template <typename Tag>
__device__ __forceinline__ float round_to_dtype(Tag t, float f) { return u2f(t, f2u(t, f)); }

// Normalize one element and apply the weight, with vLLM's two rounding points (see the header).
// x is the fp32 input (+ residual) value, w the raw bits of the weight.
template <typename Tag>
__device__ __forceinline__ float norm_weight(Tag t, float x, float rstd, uint16_t w) {
  return round_to_dtype(t, round_to_dtype(t, x * rstd) * u2f(t, w));
}

// Output formats. INVERT_SCALE: quantize with y * (1 / scale) instead of y / scale (vLLM: INT8 yes,
// FP8 no). q() takes the already scaled value and returns the raw output byte.
struct Int8Out {
  static constexpr float QMAX = 127.0f;
  static constexpr float MIN_SCALE = FLT_EPSILON;  // vLLM's min_scaling_factor for int8
  static constexpr bool INVERT_SCALE = true;
  // vLLM's float_to_int8_rn: one PTX instruction, round to nearest (ties to even) and saturate.
  __device__ __forceinline__ static uint8_t q(float v) {
    uint32_t dst;
    asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(dst) : "f"(v));
    return static_cast<uint8_t>(dst);              // low byte = the int8 code
  }
};
struct Fp8Out {
  static constexpr float QMAX = 448.0f;                 // e4m3fn max
  static constexpr float MIN_SCALE = 1.0f / (448.0f * 512.0f);  // vLLM's min_scaling_factor for fp8
  static constexpr bool INVERT_SCALE = false;
  __device__ __forceinline__ static uint8_t q(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<c10::Float8_e4m3fn>(v).x;        // round to nearest even, software path
  }
};

struct AddOp { __device__ __forceinline__ float operator()(float a, float b) const { return a + b; } };
struct MaxOp { __device__ __forceinline__ float operator()(float a, float b) const { return fmaxf(a, b); } };

// N 16-bit elements, loaded as one 8 B (N=4) or 16 B (N=8) transaction.
template <int N>
struct alignas(2 * N) Vec16 { uint16_t e[N]; };

// One block per token (row). Thread `tid` handles vectors tid, tid + THREADS, tid + 2 * THREADS, ...
// of its row in each of the three passes. With H = 4096: 1024 vectors of 8 B, so one vector per
// thread at THREADS = 1024 and four per thread at THREADS = 256.
//   Tag     : activation dtype (BF16Tag / FP16Tag)      Out     : Int8Out / Fp8Out
//   THREADS : threads per block, also the launch size   VEC     : 16-bit elements per load (4 or 8)
//   HAS_RES : add `residual` to the input first and write the sum back to `residual`
template <typename Tag, typename Out, int THREADS, int VEC, bool HAS_RES>
__global__ void __launch_bounds__(THREADS)
rms_quant_kernel(uint8_t* __restrict__ out,           // [T, H] int8 or fp8 e4m3 (raw bytes)
                 const uint16_t* __restrict__ input,  // [T, H] bf16/fp16 bits
                 const uint16_t* __restrict__ weight, // [H]
                 float* __restrict__ scales,          // [T]
                 uint16_t* residual,                  // [T, H], updated in place (HAS_RES)
                 const float eps, const int H) {
  using Vec = Vec16<VEC>;
  using BlockReduce = cub::BlockReduce<float, THREADS>;
  __shared__ typename BlockReduce::TempStorage tmp;
  __shared__ float s_rstd;
  __shared__ float s_scale;

  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int nvec = H / VEC;
  const Vec* in_v = reinterpret_cast<const Vec*>(input + row * H);
  const Vec* w_v = reinterpret_cast<const Vec*>(weight);
  Vec* res_v = HAS_RES ? reinterpret_cast<Vec*>(residual + row * H) : nullptr;
  uint8_t* out_row = out + row * H;

  // ---- pass 1: sum of squares -------------------------------------------------------------
  float ss = 0.0f;
  for (int i = tid; i < nvec; i += THREADS) {
    const Vec a = in_v[i];
    Vec r = {};
    if (HAS_RES) r = res_v[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float x = u2f(Tag{}, a.e[j]);
      if (HAS_RES) x += u2f(Tag{}, r.e[j]);
      ss += x * x;
    }
  }
  // Only thread 0 gets the block-wide result; it publishes it through shared memory.
  const float tot = BlockReduce(tmp).Reduce(ss, AddOp(), blockDim.x);
  if (tid == 0) s_rstd = rsqrtf(tot / static_cast<float>(H) + eps);
  __syncthreads();
  const float rstd = s_rstd;

  // ---- pass 2: absmax of the normalized+weighted row -> per-token scale ---------------------
  float amax = 0.0f;
  for (int i = tid; i < nvec; i += THREADS) {
    const Vec a = in_v[i];
    const Vec w = w_v[i];
    Vec r = {};
    if (HAS_RES) r = res_v[i];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float x = u2f(Tag{}, a.e[j]);
      if (HAS_RES) x += u2f(Tag{}, r.e[j]);
      const float y = norm_weight(Tag{}, x, rstd, w.e[j]);
      amax = fmaxf(amax, fabsf(y));
    }
  }
  const float mx = BlockReduce(tmp).Reduce(amax, MaxOp(), blockDim.x);
  if (tid == 0) {
    const float s = fmaxf(mx / Out::QMAX, Out::MIN_SCALE);
    s_scale = s;
    scales[row] = s;
  }
  __syncthreads();
  const float scale = s_scale;
  // INT8 multiplies every element by the reciprocal (one division here); FP8 divides every element.
  const float qscale = Out::INVERT_SCALE ? 1.0f / scale : scale;

  // ---- pass 3: normalize, quantize, write quantized row (+ updated residual) -----------------
  for (int i = tid; i < nvec; i += THREADS) {
    const Vec a = in_v[i];
    const Vec w = w_v[i];
    Vec r = {};
    if (HAS_RES) r = res_v[i];
    Vec z = {};
    uint8_t q[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) {
      float x = u2f(Tag{}, a.e[j]);
      if (HAS_RES) {
        x += u2f(Tag{}, r.e[j]);
        z.e[j] = f2u(Tag{}, x);
      }
      const float y = norm_weight(Tag{}, x, rstd, w.e[j]);
      q[j] = Out::q(Out::INVERT_SCALE ? y * qscale : y / qscale);
    }
    if (HAS_RES) res_v[i] = z;
    // Output stores are 4 B wide in every configuration, so that the VEC parameter changes the
    // LOAD width only (single-change ablation).
    uint32_t* o32 = reinterpret_cast<uint32_t*>(out_row + static_cast<int64_t>(i) * VEC);
#pragma unroll
    for (int c = 0; c < VEC / 4; ++c) {
      o32[c] = static_cast<uint32_t>(q[4 * c]) | (static_cast<uint32_t>(q[4 * c + 1]) << 8) |
               (static_cast<uint32_t>(q[4 * c + 2]) << 16) | (static_cast<uint32_t>(q[4 * c + 3]) << 24);
    }
  }
}

// Host side: grid = one block per token, block = THREADS threads, on PyTorch's current stream.
template <typename Tag, typename Out, int THREADS, int VEC, bool HAS_RES>
void launch(torch::Tensor& out, const torch::Tensor& input, const torch::Tensor& weight,
            torch::Tensor& scales, torch::Tensor& residual, double eps) {
  const int64_t T = input.size(0);
  const int H = static_cast<int>(input.size(1));
  if (T == 0) return;
  rms_quant_kernel<Tag, Out, THREADS, VEC, HAS_RES>
      <<<static_cast<unsigned>(T), THREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
          reinterpret_cast<uint8_t*>(out.data_ptr()),
          reinterpret_cast<const uint16_t*>(input.data_ptr()),
          reinterpret_cast<const uint16_t*>(weight.data_ptr()),
          scales.data_ptr<float>(),
          HAS_RES ? reinterpret_cast<uint16_t*>(residual.data_ptr()) : nullptr,
          static_cast<float>(eps), H);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// THREADS and VEC are template parameters (compile-time constants, as in vLLM), so the four
// configurations are four separate kernels; these two functions pick one at run time.
template <typename Tag, typename Out, bool HAS_RES>
void dispatch_tv(int64_t threads, int64_t vec, torch::Tensor& out, const torch::Tensor& input,
                 const torch::Tensor& weight, torch::Tensor& scales, torch::Tensor& residual,
                 double eps) {
  if (threads == 1024 && vec == 4) launch<Tag, Out, 1024, 4, HAS_RES>(out, input, weight, scales, residual, eps);
  else if (threads == 1024 && vec == 8) launch<Tag, Out, 1024, 8, HAS_RES>(out, input, weight, scales, residual, eps);
  else if (threads == 256 && vec == 4) launch<Tag, Out, 256, 4, HAS_RES>(out, input, weight, scales, residual, eps);
  else if (threads == 256 && vec == 8) launch<Tag, Out, 256, 8, HAS_RES>(out, input, weight, scales, residual, eps);
  else TORCH_CHECK(false, "unsupported (threads, vec) = (", threads, ", ", vec, "); use threads in {256,1024}, vec in {4,8}");
}

template <typename Tag, typename Out>
void dispatch_res(bool has_res, int64_t threads, int64_t vec, torch::Tensor& out,
                  const torch::Tensor& input, const torch::Tensor& weight, torch::Tensor& scales,
                  torch::Tensor& residual, double eps) {
  if (has_res) dispatch_tv<Tag, Out, true>(threads, vec, out, input, weight, scales, residual, eps);
  else dispatch_tv<Tag, Out, false>(threads, vec, out, input, weight, scales, residual, eps);
}

// Python entry point. out: int8 or float8_e4m3fn [T, H]; input / weight / residual: bf16 or fp16;
// scales: float32 with T elements. threads: block size, 1024 (the caller applies vLLM's rule
// min(H, 1024), see v1_standalone.py) or 256. vec: elements per load, 4 or 8.
// residual: pass an EMPTY tensor (numel() == 0) for "no residual".
void rms_quant(torch::Tensor out, torch::Tensor input, torch::Tensor weight, torch::Tensor scales,
               double eps, torch::Tensor residual, int64_t threads, int64_t vec) {
  TORCH_CHECK(input.is_cuda() && out.is_cuda() && weight.is_cuda() && scales.is_cuda(), "CUDA tensors required");
  TORCH_CHECK(input.dim() == 2 && input.is_contiguous(), "input must be contiguous [T, H]");
  TORCH_CHECK(out.is_contiguous() && out.sizes() == input.sizes(), "out must be contiguous [T, H]");
  TORCH_CHECK(weight.is_contiguous() && weight.dim() == 1 && weight.size(0) == input.size(1), "weight [H]");
  TORCH_CHECK(weight.scalar_type() == input.scalar_type(), "weight dtype must match input dtype");
  TORCH_CHECK(scales.scalar_type() == at::kFloat && scales.numel() == input.size(0) && scales.is_contiguous(),
              "scales must be contiguous float32 with T elements");
  const int64_t H = input.size(1);
  TORCH_CHECK(H % vec == 0 && H % 8 == 0, "hidden size must be a multiple of 8 (and of vec)");
  // The kernel reads whole 8 B / 16 B vectors, so rows must start on a vector boundary.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(input.data_ptr()) % (2 * vec) == 0, "input not aligned for vec=", vec);
  const bool has_res = residual.numel() > 0;
  if (has_res) {
    TORCH_CHECK(residual.is_cuda() && residual.is_contiguous() && residual.sizes() == input.sizes() &&
                    residual.scalar_type() == input.scalar_type(),
                "residual must match input");
  }
  c10::cuda::CUDAGuard guard(input.device());
  const bool is_fp8 = out.scalar_type() == at::kFloat8_e4m3fn;
  TORCH_CHECK(is_fp8 || out.scalar_type() == at::kChar, "out must be int8 or float8_e4m3fn");
  if (input.scalar_type() == at::kBFloat16) {
    if (is_fp8) dispatch_res<BF16Tag, Fp8Out>(has_res, threads, vec, out, input, weight, scales, residual, eps);
    else dispatch_res<BF16Tag, Int8Out>(has_res, threads, vec, out, input, weight, scales, residual, eps);
  } else if (input.scalar_type() == at::kHalf) {
    if (is_fp8) dispatch_res<FP16Tag, Fp8Out>(has_res, threads, vec, out, input, weight, scales, residual, eps);
    else dispatch_res<FP16Tag, Int8Out>(has_res, threads, vec, out, input, weight, scales, residual, eps);
  } else {
    TORCH_CHECK(false, "input must be bfloat16 or float16");
  }
}

// Compiler that built this module, saved in env.json with every result.
std::string build_info() {
  return std::string("nvcc ") + std::to_string(__CUDACC_VER_MAJOR__) + "." +
         std::to_string(__CUDACC_VER_MINOR__) + "." + std::to_string(__CUDACC_VER_BUILD__) +
         ", CUDART_VERSION " + std::to_string(CUDART_VERSION);
}

}  // namespace v1sa

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rms_quant", &v1sa::rms_quant,
        "fused (residual add +) RMSNorm + dynamic per-token quant; args: out, input, weight, scales, "
        "eps, residual (empty = none), threads {256,1024}, vec {4,8}");
  m.def("build_info", &v1sa::build_info);
}
