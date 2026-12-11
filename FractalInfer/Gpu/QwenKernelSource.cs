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
    public const string AttentionGqaToken = "attention_gqa_token";
    public const string SplitQkvRope = "split_qkv_rope";
    public const string SwiGluRows = "swiglu_rows";
    public const string CopyRow = "copy_row";

    public static readonly string[] Names =
    [
        RmsNorm, AddInPlace, BiasAdd, F32ToF16, SwiGlu, RopeNeoX, EmbedTokens, WriteKv, AttentionGqa, AttentionGqaToken, SplitQkvRope, SwiGluRows, CopyRow,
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

        __global__ void rope_neox(float* states, const float* invFreq, const int* position0, int tokens, int heads, int dim) {
            int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (index >= tokens * heads)
                return;
            int half = dim >> 1;
            float* head = states + (long long)index * dim;
            float position = (float)(*position0 + index / heads);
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

        __global__ void write_kv(const float* k, const float* v, float* keyCache, float* valueCache, const int* position0, int seq, int kvHeads, int dim, int maxContext) {
            int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            int total = seq * kvHeads * dim;
            if (index >= total)
                return;
            int tmp = index;
            int d = tmp % dim;
            tmp /= dim;
            int h = tmp % kvHeads;
            int s = tmp / kvHeads;
            int p0 = *position0;
            long long src = ((long long)s * kvHeads + h) * dim + d;
            long long dst = ((long long)h * maxContext + (p0 + s)) * dim + d;
            keyCache[dst] = k[src];
            valueCache[dst] = v[src];
        }

        // grid: (heads, seq). One query head of one token. Scores live in dynamic shared memory.
        // length = *position0 + blockIdx.y + 1. keyCache is [kvHeads, maxContext, dim].
        __global__ void attention_gqa(const float* q, const float* keyCache, const float* valueCache, float* attn, const int* position0, int heads, int kvHeads, int dim, int maxContext, float scale) {
            int h = (int)blockIdx.x;
            int s = (int)blockIdx.y;
            if (h >= heads)
                return;
            extern __shared__ float score[];
            const float negInf = __int_as_float(0xFF800000);
            int length = *position0 + s + 1;
            int kvHead = h / (heads / kvHeads);
            const float* query = q + ((long long)s * heads + h) * dim;
            const float* keys = keyCache + (long long)kvHead * maxContext * dim;
            const float* values = valueCache + (long long)kvHead * maxContext * dim;
            float* output = attn + ((long long)s * heads + h) * dim;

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

        // One token, scores in a global buffer of [heads, maxContext]. Used when the chunk does not fit in shared memory.
        __global__ void attention_gqa_token(const float* q, const float* keyCache, const float* valueCache, float* attn, float* scores, int heads, int kvHeads, int dim, int maxContext, int length, float scale) {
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

        // fused [seq, qDim + kvDim + kvDim] row is [Q | K | V]. Add bias, pack Q/K/V, RoPE on Q and K.
        __global__ void split_qkv_rope(const float* fused, const float* bias, float* q, float* k, float* v, const float* invFreq, const int* position0, int seq, int qHeads, int kvHeads, int dim) {
            int totalHeads = qHeads + kvHeads + kvHeads;
            int index = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (index >= seq * totalHeads)
                return;
            int token = index / totalHeads;
            int head = index - token * totalHeads;
            int p0 = *position0;
            int position = p0 + token;
            int half = dim >> 1;
            int qCols = qHeads * dim;
            int kCols = kvHeads * dim;
            int fusedCols = qCols + kCols + kCols;
            bool isQ = head < qHeads;
            bool isK = !isQ && head < qHeads + kvHeads;
            int local = isQ ? head : isK ? head - qHeads : head - qHeads - kvHeads;
            int srcBase = isQ ? local * dim : isK ? qCols + local * dim : qCols + kCols + local * dim;
            const float* src = fused + (long long)token * fusedCols + srcBase;
            const float* b = bias + srcBase;
            float* dst = isQ ? q + ((long long)token * qHeads + local) * dim
                       : isK ? k + ((long long)token * kvHeads + local) * dim
                             : v + ((long long)token * kvHeads + local) * dim;
            for (int d = 0; d < dim; d++)
                dst[d] = src[d] + b[d];
            if (!isQ && !isK)
                return;
            for (int i = 0; i < half; i++) {
                float angle = (float)position * invFreq[i];
                float c = cosf(angle);
                float s = sinf(angle);
                float x0 = dst[i];
                float x1 = dst[i + half];
                dst[i] = x0 * c - x1 * s;
                dst[i + half] = x1 * c + x0 * s;
            }
        }

        // fused [seq, 2 * inter] row is [gate | up]. Write silu(gate) * up to a packed [seq, inter] buffer.
        __global__ void swiglu_rows(const float* fused, float* gate, int rows, int inter) {
            int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            int n = rows * inter;
            if (i >= n)
                return;
            int row = i / inter;
            int col = i - row * inter;
            const float* src = fused + (long long)row * (inter * 2);
            float x = src[col];
            float up = src[inter + col];
            float silu;
            if (x >= 80.f)
                silu = x;
            else if (x <= -80.f)
                silu = 0.f;
            else
                silu = x / (1.f + expf(-x));
            gate[i] = silu * up;
        }

        __global__ void copy_row(const float* src, float* dst, int row, int dim) {
            int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
            if (d < dim)
                dst[d] = src[(long long)row * dim + d];
        }

        }
        """;
}
