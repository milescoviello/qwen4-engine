#include <cooperative_groups.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#include "hcmix.cuh"

namespace q4 {
namespace {

namespace cg = cooperative_groups;
constexpr int NE = 2048, HC = 4, HCD = NE * HC, LR = 256, LS = LR / 16;
// down: row tiles of RT, K in BC block chunks (two per stream) of 8 warps, AS steps of 16 per warp; part row stride PS
constexpr int RT = 32, BC = 8, AS = HCD / BC / 8 / 16, PS = 512;
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ uint32_t bf16_round(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
}
// two values as bf16 pairs: hi = round(v), lo = round(v - hi)
__device__ __forceinline__ void split2(float v0, float v1, uint32_t& hi, uint32_t& lo) {
    const uint32_t h0 = bf16_round(v0), h1 = bf16_round(v1);
    hi = h0 | (h1 << 16);
    lo = bf16_round(v0 - __uint_as_float(h0 << 16)) | (bf16_round(v1 - __uint_as_float(h1 << 16)) << 16);
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Args {
    const float* res;
    const float* norm;
    const uint16_t* down;
    int rows;
    const uint16_t* up;
    int T;
    float* rinv;
    float* part;
    uint4* lf;
    float* lo_inj;
    float* mixed;
    uint8_t* qf;  // optional: mixed as the int8 kernels' input (QAct)
    float* qs;
    uint4* bf;  // optional: mixed as the BF16 kernel's input (BAct)
};

__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ uint4 frag4(float x0, float x1, float x2, float x3) {
    uint32_t h0, l0, h1, l1;
    split2(x0, x1, h0, l0);
    split2(x2, x3, h1, l1);
    return make_uint4(h0, h1, l0, l1);
}

// Weights are the A operand (16 rows), tokens the B operand (8 per tile). Within each 16-wide K step a lane takes the
// 4 consecutive values at 4c, so one 8-byte load per row and one 16-byte activation load serve the whole fragment.
template <int NT>
__global__ void __launch_bounds__(256, 1) k_hc_mix(Args a) {
    cg::grid_group grid = cg::this_grid();
    __shared__ float red[8][NT][2][4][32];
    __shared__ float gate[2][HC][16][NT * 8];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, c = lane & 3;
    const int rtiles = (a.rows + RT - 1) / RT, aunits = rtiles * BC;
    // A: the down/inject projection of res * norm, block unit = 32 rows x 1024 K (half a stream); idle warps take the
    // inverse RMS of each (token, stream)
    for (int bu = blockIdx.x; bu < aunits; bu += gridDim.x) {
        const int tile = bu % rtiles, bc = bu / rtiles, k0 = bc * (HCD / BC) + w * (HCD / BC / 8);
        uint2 wt[2][2][AS];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int row = tile * RT + 16 * h + 8 * e + g;
                const uint2* wp = reinterpret_cast<const uint2*>(a.down + (int64_t)row * HCD + k0 + 4 * c);
#pragma unroll
                for (int s = 0; s < AS; ++s) wt[h][e][s] = row < a.rows ? __ldg(wp + 4 * s) : make_uint2(0, 0);
            }
        {
            const int64_t lines = (int64_t)HCD * LR * 2 / 128, per = (lines + aunits * 256 - 1) / (aunits * 256);
            const char* up = reinterpret_cast<const char*>(a.up);
            for (int64_t i = ((int64_t)bu * 256 + threadIdx.x) * per, e = i + per; i < e && i < lines; ++i)
                asm volatile("prefetch.global.L2 [%0];" ::"l"(up + i * 128));
        }
        float acc[NT][2][4] = {};
#pragma unroll
        for (int s = 0; s < AS; ++s) {
            const int k = k0 + 16 * s + 4 * c;
            const float4 nw = *reinterpret_cast<const float4*>(a.norm + k);
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const int t = tt * 8 + g;
                float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < a.T) x = *reinterpret_cast<const float4*>(a.res + (int64_t)t * HCD + k);
                const uint4 f = frag4(x.x * nw.x, x.y * nw.y, x.z * nw.z, x.w * nw.w);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t A[4] = {wt[h][0][s].x, wt[h][1][s].x, wt[h][0][s].y, wt[h][1][s].y};
                    mma_bf16(acc[tt][h], A, f.x, f.y);
                    mma_bf16(acc[tt][h], A, f.z, f.w);
                }
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int q = 0; q < 4; ++q) red[w][tt][h][q][lane] = acc[tt][h][q];
        __syncthreads();
        for (int o = threadIdx.x; o < NT * 8 * RT; o += 256) {
            const int rr = o % RT, t = o / RT, h = rr / 16, r16 = rr % 16;
            const int q = (r16 >= 8 ? 2 : 0) + (t & 1), ln = 4 * (r16 % 8) + ((t % 8) >> 1);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) sum += red[j][t / 8][h][q][ln];
            if (t < a.T && tile * RT + rr < a.rows) a.part[((int64_t)bc * 16 + t) * PS + tile * RT + rr] = sum;
        }
        __syncthreads();
    }
    {
        const int gw = (gridDim.x - 1 - blockIdx.x) * 8 + w;
        for (int u = gw; u < a.T * HC; u += gridDim.x * 8) {
            const float4* x = reinterpret_cast<const float4*>(a.res + (int64_t)u * NE);
            float ss = 0.0f;
#pragma unroll 4
            for (int i = lane; i < NE / 4; i += 32) {
                const float4 v = x[i];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) a.rinv[u] = rsqrtf(ss / NE + EPS);
        }
    }
    grid.sync();
    // B: the partials added in order with each stream's inverse RMS; silu(lo / 4) as fragments and to lo_inj, the
    // inject logits to lo_inj
    {
        const int quads = (a.rows + 3) / 4, items = NT * 8 * quads;
        for (int i = blockIdx.x * 256 + threadIdx.x; i < items; i += gridDim.x * 256) {
            const int q = i % quads, t = i / quads, r = 4 * q;
            float v[4] = {0.f, 0.f, 0.f, 0.f};
            if (t < a.T) {
#pragma unroll
                for (int bc = 0; bc < BC; ++bc) {
                    const float sc = a.rinv[t * HC + bc / (BC / HC)];
                    const float4 p = *reinterpret_cast<const float4*>(a.part + ((int64_t)bc * 16 + t) * PS + r);
                    v[0] += sc * p.x;
                    v[1] += sc * p.y;
                    v[2] += sc * p.z;
                    v[3] += sc * p.w;
                }
                if (r < LR)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float x = v[j] * (1.0f / HC);
                        v[j] = x * sigm(x);
                    }
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (r + j < a.rows) a.lo_inj[(int64_t)t * a.rows + r + j] = v[j];
            }
            if (r < LR)
                a.lf[((int64_t)(t >> 3) * LS + q / 4) * 32 + 4 * (t & 7) + q % 4] = frag4(v[0], v[1], v[2], v[3]);
        }
    }
    grid.sync();
    // C: up (K = 256), warp = 16 positions of one stream, block = 2 position tiles x 4 streams; then the mix
    for (int bp = blockIdx.x; bp < NE / 32; bp += gridDim.x) {
        const int j = w & 3, i0 = bp * 32 + (w >> 2) * 16;
        uint2 wt[2][LS];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const uint2* wp = reinterpret_cast<const uint2*>(a.up + ((int64_t)j * NE + i0 + 8 * e + g) * LR + 4 * c);
#pragma unroll
            for (int s = 0; s < LS; ++s) wt[e][s] = __ldg(wp + 4 * s);
        }
        float acc[NT][4] = {};
#pragma unroll
        for (int s = 0; s < LS; ++s) {
            const uint32_t A[4] = {wt[0][s].x, wt[1][s].x, wt[0][s].y, wt[1][s].y};
#pragma unroll
            for (int tt = 0; tt < NT; ++tt) {
                const uint4 f = a.lf[((int64_t)tt * LS + s) * 32 + lane];
                mma_bf16(acc[tt], A, f.x, f.y);
                mma_bf16(acc[tt], A, f.z, f.w);
            }
        }
#pragma unroll
        for (int tt = 0; tt < NT; ++tt)
#pragma unroll
            for (int q = 0; q < 4; ++q) gate[w >> 2][j][g + 8 * (q >> 1)][tt * 8 + 2 * c + (q & 1)] = sigm(acc[tt][q]);
        __syncthreads();
        // a warp per token, a lane per position: the block's 32 positions are one 32-wide block of the next
        // matmul's input, quantized (and split to BF16) here exactly as quantize_act and prep_bf16 do, zeros past T
        for (int t = w; t < 16; t += 8) {
            const int i = bp * 32 + lane;
            float m = 0.0f;
            if (t < a.T) {
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    const int k = s * NE + i;
                    m +=
                        a.res[(int64_t)t * HCD + k] * a.norm[k] * a.rinv[t * HC + s] * gate[lane / 16][s][lane % 16][t];
                }
                m *= 1.0f / HC;
                a.mixed[(int64_t)t * NE + i] = m;
            }
            if (a.qf != nullptr) {
                const float amax = wmax(fabsf(m)), dx = amax / 127.0f;
                const float q = amax > 0.0f ? rintf(m / dx) : 0.0f, r = m - dx * q;
                const float ar = wmax(fabsf(r)), dr = ar / 127.0f;
                const float qr = ar > 0.0f ? rintf(r / dr) : 0.0f;
                const int dlane = 4 * (t & 7) + ((lane & 15) >> 2), half = lane >> 4;
                uint8_t* f = a.qf + (((int64_t)(t >> 3) * (NE / 32) + bp) * 32 + dlane) * 16 + (lane & 3);
                f[4 * half] = (uint8_t)(int8_t)q;
                f[8 + 4 * half] = (uint8_t)(int8_t)qr;
                if (lane == 0) {
                    float* sc = a.qs + ((int64_t)bp * 8 + (t & 7)) * 4 + 2 * (t >> 3);
                    sc[0] = dx;
                    sc[1] = dr;
                }
            }
            if (a.bf != nullptr) {
                const float m1 = __shfl_down_sync(0xffffffffu, m, 1), m2 = __shfl_down_sync(0xffffffffu, m, 2),
                            m3 = __shfl_down_sync(0xffffffffu, m, 3);
                if ((lane & 3) == 0)
                    a.bf[((int64_t)(t >> 3) * (NE / 16) + 2 * bp + (lane >> 4)) * 32 + 4 * (t & 7) +
                         ((lane & 15) >> 2)] = frag4(m, m1, m2, m3);
            }
        }
        __syncthreads();
    }
}

void check(const char* w) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("hcmix ") + w + ": " + cudaGetErrorString(e));
}

}  // namespace

HcScratch hc_alloc() {
    HcScratch s;
    if (cudaMalloc(&s.rinv, 16 * HC * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.part, (size_t)BC * 16 * PS * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.lf, 2ull * (LR / 16) * 32 * sizeof(uint4)) != cudaSuccess)
        throw std::runtime_error("hc_alloc: out of VRAM");
    return s;
}

void hc_free(HcScratch& s) {
    cudaFree(s.rinv);
    cudaFree(s.part);
    cudaFree(s.lf);
    s = HcScratch{};
}

void hc_mix(const float* res, const float* norm, const uint16_t* down, int down_rows, const uint16_t* up, int T,
            HcScratch& s, float* lo_inj, float* mixed, QAct* qa, BAct* ba, cudaStream_t st) {
    if (T < 1 || T > 16 || down_rows > 512) throw std::runtime_error("hc_mix: bad shape");
    static int grid[2] = {0, 0};
    const int nt = T > 8 ? 1 : 0;
    void* fn = nt ? (void*)k_hc_mix<2> : (void*)k_hc_mix<1>;
    if (grid[nt] == 0) {
        int dev = 0, sms = 0, per = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per, fn, 256, 0);
        grid[nt] = sms * per;
    }
    Args a{res,
           norm,
           down,
           down_rows,
           up,
           T,
           s.rinv,
           s.part,
           s.lf,
           lo_inj,
           mixed,
           qa ? reinterpret_cast<uint8_t*>(qa->frag) : nullptr,
           qa ? reinterpret_cast<float*>(qa->scale) : nullptr,
           ba ? ba->frag : nullptr};
    if (qa) {
        qa->T = T;
        qa->K = NE;
    }
    if (ba) {
        ba->T = T;
        ba->K = NE;
    }
    void* args[] = {&a};
    if (cudaLaunchCooperativeKernel(fn, grid[nt], 256, args, 0, st) != cudaSuccess) check("launch");
    check("hc_mix");
}

}  // namespace q4
