namespace FractalInfer;

/// <summary>
/// CUDA C for the non-GEMM part of the Qwen2 forward pass. NVRTC compiles this
/// for the device's compute capability at runtime. GEMM is cuBLAS, not a kernel here.
/// The float32 reference is <see cref="TensorMath"/> and <see cref="Qwen2Model"/>.
/// </summary>
public static class QwenKernelSource
{
    public const string RmsNorm = "rms_norm";
    public const string AddInPlace = "add_inplace";
    public const string BiasAdd = "bias_add";
    public const string F32ToF16 = "f32_to_f16";
    public const string SwiGlu = "swiglu";
    public const string RopeNeoX = "rope_neox";
    public const string EmbedTokens = "embed_tokens";
    public const string WriteKv = "write_kv";
    public const string AttentionGqa = "attention_gqa";
    public const string CopyRow = "copy_row";

    public static readonly string[] Names =
    [
        RmsNorm, AddInPlace, BiasAdd, F32ToF16, SwiGlu, RopeNeoX, EmbedTokens, WriteKv, AttentionGqa, CopyRow,
    ];

    public const string Cuda =
        """
        #include <cuda_fp16.h>

        // Block size must be a multiple of 32. The host launches 128 or 256 threads.

        extern "C" {

        __device__ float block_sum(float v) {
            __shared__ float smem[32];
            int lane = threadIdx.x & 31;
            int wid = threadIdx.x >> 5;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v += __shfl_down_sync(0xffffffff, v, offset);
            if (lane == 0)
                smem[wid] = v;
            __syncthreads();
            int nwarps = (blockDim.x + 31) >> 5;
            v = (threadIdx.x < nwarps) ? smem[lane] : 0.f;
            if (wid == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    v += __shfl_down_sync(0xffffffff, v, offset);
                if (lane == 0)
                    smem[0] = v;
            }
            __syncthreads();
            return smem[0];
        }

        __device__ float block_max(float v) {
            const float negInf = __int_as_float(0xFF800000);
            __shared__ float smem[32];
            int lane = threadIdx.x & 31;
            int wid = threadIdx.x >> 5;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
                v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
            if (lane == 0)
                smem[wid] = v;
            __syncthreads();
            int nwarps = (blockDim.x + 31) >> 5;
            v = (threadIdx.x < nwarps) ? smem[lane] : negInf;
            if (wid == 0) {
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                    v = fmaxf(v, __shfl_down_sync(0xffffffff, v, offset));
                if (lane == 0)
                    smem[0] = v;
            }
            __syncthreads();
            return smem[0];
        }

        __global__ void rms_norm(const float* x, const float* w, float* y, int rows, int dim, float eps) {
            int row = (int)blockIdx.x;
            if (row >= rows)
                return;
            const float* src = x + (long long)row * dim;
            float* dst = y + (long long)row * dim;
            float ss = 0.f;
            for (int d = (int)threadIdx.x; d < dim; d += (int)blockDim.x) {
                float v = src[d];
                ss += v * v;
            }
            ss = block_sum(ss);
            float inv = rsqrtf(ss / (float)dim + eps);
            for (int d = (int)threadIdx.x; d < dim; d += (int)blockDim.x)
                dst[d] = w[d] * src[d] * inv;
        }

        __global__ void add_inplace(float* dst, const float* src, int n) {
            int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < n)
                dst[i] += src[i];
        }

        __global__ void bias_add(float* y, const float* bias, int n, int cols) {
            int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < n)
                y[i] += bias[i % cols];
        }

        __global__ void f32_to_f16(const float* src, __half* dst, int n) {
            int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (i < n)
                dst[i] = __float2half(src[i]);
        }

        __global__ void swiglu(float* gate, const float* up, int n) {
            int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (i >= n)
                return;
            float x = gate[i];
            float silu;
            if (x >= 80.f)
                silu = x;
            else if (x <= -80.f)
                silu = 0.f;
            else
                silu = x / (1.f + expf(-x));
            gate[i] = silu * up[i];
        }

        __global__ void rope_neox(float* states, const float* invFreq, int tokens, int heads, int dim, int position0) {
            int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (index >= tokens * heads)
                return;
            int half = dim >> 1;
            float* head = states + (long long)index * dim;
            float position = (float)(position0 + index / heads);
            for (int i = 0; i < half; i++) {
                float angle = position * invFreq[i];
                float c = cosf(angle);
                float s = sinf(angle);
                float x0 = head[i];
                float x1 = head[i + half];
                head[i] = x0 * c - x1 * s;
                head[i + half] = x1 * c + x0 * s;
            }
        }

        __global__ void embed_tokens(const __half* table, const int* ids, float* hidden, int n, int dim) {
            int t = (int)blockIdx.x;
            if (t >= n)
                return;
            const __half* row = table + (long long)ids[t] * dim;
            float* dst = hidden + (long long)t * dim;
            for (int d = (int)threadIdx.x; d < dim; d += (int)blockDim.x)
                dst[d] = __half2float(row[d]);
        }

        __global__ void write_kv(const float* k, const float* v, float* keyCache, float* valueCache, int seq, int kvHeads, int dim, int maxContext, int position0) {
            int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            int total = seq * kvHeads * dim;
            if (index >= total)
                return;
            int tmp = index;
            int d = tmp % dim;
            tmp /= dim;
            int h = tmp % kvHeads;
            int s = tmp / kvHeads;
            long long src = ((long long)s * kvHeads + h) * dim + d;
            long long dst = ((long long)h * maxContext + (position0 + s)) * dim + d;
            keyCache[dst] = k[src];
            valueCache[dst] = v[src];
        }

        // One query head. q and attn are this token only: [heads, dim].
        // keyCache and valueCache are [kvHeads, maxContext, dim]. length is the causal count.
        __global__ void attention_gqa(const float* q, const float* keyCache, const float* valueCache, float* attn, float* scores, int heads, int kvHeads, int dim, int maxContext, int length, float scale) {
            int h = (int)blockIdx.x;
            if (h >= heads)
                return;
            const float negInf = __int_as_float(0xFF800000);
            int kvHead = h / (heads / kvHeads);
            const float* query = q + (long long)h * dim;
            const float* keys = keyCache + (long long)kvHead * maxContext * dim;
            const float* values = valueCache + (long long)kvHead * maxContext * dim;
            float* score = scores + (long long)h * maxContext;
            float* output = attn + (long long)h * dim;

            for (int t = (int)threadIdx.x; t < length; t += (int)blockDim.x) {
                const float* key = keys + (long long)t * dim;
                float dot = 0.f;
                for (int d = 0; d < dim; d++)
                    dot += query[d] * key[d];
                score[t] = dot * scale;
            }
            __syncthreads();

            float maxv = negInf;
            for (int t = (int)threadIdx.x; t < length; t += (int)blockDim.x)
                maxv = fmaxf(maxv, score[t]);
            maxv = block_max(maxv);

            float sum = 0.f;
            for (int t = (int)threadIdx.x; t < length; t += (int)blockDim.x) {
                float e = expf(score[t] - maxv);
                score[t] = e;
                sum += e;
            }
            sum = block_sum(sum);
            float inv = 1.f / sum;
            for (int d = (int)threadIdx.x; d < dim; d += (int)blockDim.x) {
                float acc = 0.f;
                for (int t = 0; t < length; t++)
                    acc += score[t] * values[(long long)t * dim + d];
                output[d] = acc * inv;
            }
        }

        __global__ void copy_row(const float* src, float* dst, int row, int dim) {
            int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (d < dim)
                dst[d] = src[(long long)row * dim + d];
        }

        }
        """;
}
