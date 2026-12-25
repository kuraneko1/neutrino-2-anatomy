// SPDX-License-Identifier: MIT
// Dense attention input is transient. The only persistent state is the byte bank.
#pragma once
#include "kvpack.h"
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace kvpack {
struct Args {
    unsigned char * bank;
    const float * current;
    const int64_t * pos;
    half * view;
    int heads, n, layer;
};
constexpr unsigned mask = 0xffffffffu;
static __device__ float sign(int layer, int head, int d, int width) {
    unsigned seed = (unsigned(layer) * 0x9e3779b9u) ^ 0x51a7c3u;
    unsigned x = seed * 0x9e3779b1u ^ unsigned(head) * 0x85ebca77u ^ unsigned(d / width) * 0xc2b2ae3du;
    x = (x ^ (x >> 16)) * 2146121005u;
    x = (x ^ (x >> 15)) * 2221713035u;
    x ^= x >> 16;
    return (x >> (d % width)) & 1 ? -1.f : 1.f;
}

// One warp handles one vector. The first stages operate on each lane's local coordinates.
template <int W> static __device__ void hadamard(float (&x)[W]) {
#pragma unroll
    for (int bit = 1; bit < W; bit *= 2) {
#pragma unroll
        for (int i = 0; i < W; ++i) {
            if (!(i & bit)) {
                float u = x[i], v = x[i + bit];
                x[i] = u + v;
                x[i + bit] = u - v;
            }
        }
    }
#pragma unroll
    for (int bit = 1; bit < 32; bit *= 2) {
#pragma unroll
        for (int i = 0; i < W; ++i) {
            float y = __shfl_xor_sync(mask, x[i], bit);
            x[i] = y + ((threadIdx.x & bit) ? -x[i] : x[i]);
        }
    }
#pragma unroll
    for (int i = 0; i < W; ++i)
        x[i] *= rsqrtf(32.f * W);
}
template <int W> static __device__ float rms(float (&x)[W]) {
    float sum = 0;
#pragma unroll
    for (int i = 0; i < W; i++)
        sum += x[i] * x[i];
#pragma unroll
    for (int i = 16; i; i /= 2)
        sum += __shfl_xor_sync(mask, sum, i);
    return sqrtf(sum / (32 * W) + 1.e-12f);
}
// Positive half of the symmetric quantizers documented in docs/kv.md.
static __constant__ float values[3][8] = {{.4521484375f, 1.5048828125f},
                                          {.24365234375f, .75146484375f, 1.333984375f, 2.12890625f},
                                          {.125244140625f, .379150390625f, .64306640625f, .92431640625f, 1.2333984375f,
                                           1.58984375f, 2.033203125f, 2.677734375f}};
static __constant__ float cuts[3][7] = {
    {.97832f}, {.497485f, 1.04274f, 1.731665f}, {.252175f, .511155f, .78378f, 1.07904f, 1.411755f, 1.81107f, 2.3549f}};
template <int N> static __device__ int encode(float v) {
    constexpr int h = 1 << (N - 1);
    int c = 0;
#pragma unroll
    for (int i = 0; i < h - 1; ++i)
        c += v < 0 ? -v > cuts[N - 2][i] : v >= cuts[N - 2][i];
    return v < 0 ? h - 1 - c : h + c;
}
template <int N> static __device__ float code(int c) {
    constexpr int h = 1 << (N - 1);
    return c < h ? -values[N - 2][h - 1 - c] : values[N - 2][c - h];
}
static __device__ int sealed(int end) {
    return max(0, end - prefix - hold) / block;
}
static __device__ int slot(int t) {
    return t < prefix ? t : prefix + (t - prefix) % tail;
}
template <int D, int N> static __device__ half * meta(Args a, int b, int h) {
    constexpr int stride = 2 * D + block + block * D * N / 16;
    return (half *)(a.bank + 16) + size_t(prefix + tail) * a.heads * D + (size_t(b) * a.heads + h) * stride;
}

// Reconstruct only the current layer. Newly appended rows enter attention at FP16.
// If a long suffix was dropped, recover the surviving partial block from packed storage.
template <int D, int N> static __global__ void materialize(Args a) {
    constexpr int W = D / 32;
    int start = int(a.pos[0]), t = blockIdx.x * 4 + threadIdx.x / 32, h = blockIdx.y, l = threadIdx.x % 32;
    int old = *(const int *)a.bank;
    int stop = prefix + block * sealed(old > start + hold ? old : start);
    int d = h * D + l * W;
    size_t pitch = a.heads * D;
    half * out = a.view + t * pitch + d;
    if (t >= start + a.n) {
#pragma unroll
        for (int i = 0; i < W; ++i)
            out[i] = __float2half(0.f);
    } else if (t >= start) {
#pragma unroll
        for (int i = 0; i < W; ++i)
            out[i] = __float2half(a.current[(t - start) * pitch + d + i]);
    } else if (t < prefix || t >= stop) {
        const half * raw = (const half *)(a.bank + 16) + slot(t) * pitch + d;
#pragma unroll
        for (int i = 0; i < W; ++i)
            out[i] = raw[i];
    } else {
        int j = (t - prefix) % block;
        const half * m = meta<D, N>(a, (t - prefix) / block, h);
        const unsigned * words = (const unsigned *)(m + 2 * D + block) + j * W * N;
        float x[W];
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int c = 0;
#pragma unroll
            for (int bit = 0; bit < N; ++bit)
                c |= ((words[i * N + bit] >> l) & 1) << bit;
            x[i] = code<N>(c);
        }
        hadamard(x);
        float gain = __half2float(m[2 * D + j]);
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int k = l * W + i;
            float z = x[i] * gain * sign(a.layer, h, k, W);
            out[i] = __float2half(__half2float(m[k]) + __half2float(m[k + D]) * z);
        }
    }
}
template <int D, int N> static __global__ void seal(Args a) {
    constexpr int W = D / 32;
    int start = int(a.pos[0]), b = sealed(start) + int(blockIdx.x);
    if (b >= sealed(start + a.n))
        return;
    int h = blockIdx.y, l = threadIdx.x % 32;
    half * m = meta<D, N>(a, b, h);
    unsigned * words = (unsigned *)(m + 2 * D + block);
    size_t pitch = a.heads * D;
    const half * in = a.view + (prefix + b * block) * pitch + h * D;
    __shared__ float mu[D], sd[D];
    for (int k = threadIdx.x; k < D; k += blockDim.x) {
        float s = 0, ss = 0;
        for (int t = 0; t < block; ++t) {
            float x = __half2float(in[t * pitch + k]);
            s += x;
            ss += x * x;
        }
        float mean = __half2float(__float2half(s / block));
        float stddev = sqrtf(fmaxf(0.f, ss / block - mean * mean) + 1.e-8f);
        m[k] = __float2half(mean);
        m[D + k] = __float2half(stddev);
        mu[k] = mean;
        sd[k] = __half2float(m[D + k]);
    }
    __syncthreads();
    for (int t = threadIdx.x / 32; t < block; t += 4) {
        float x[W];
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int k = l * W + i;
            x[i] = (__half2float(in[t * pitch + k]) - mu[k]) / sd[k];
        }
        float norm = __half2float(__float2half(rms(x)));
#pragma unroll
        for (int i = 0; i < W; ++i)
            x[i] *= sign(a.layer, h, l * W + i, W) / fmaxf(norm, 1.e-6f);
        hadamard(x);
#pragma unroll
        for (int i = 0; i < W; ++i) {
            int c = encode<N>(x[i]);
            x[i] = code<N>(c);
#pragma unroll
            for (int bit = 0; bit < N; ++bit) {
                unsigned word = __ballot_sync(mask, (c >> bit) & 1);
                if (l == 0)
                    words[(t * W + i) * N + bit] = word;
            }
        }
        float gain = norm / rms(x);
        if (l == 0)
            m[2 * D + t] = __float2half(gain);
    }
}
template <int D> static __global__ void retain(Args a) {
    int end = int(a.pos[0]) + a.n;
    int t = blockIdx.x;
    if (t >= prefix)
        t += max(0, end - prefix - tail);
    if (t >= end)
        return;
    // Preserve the original FP16 rows for a short rollback across a block
    // boundary. Rebuild a longer rewind's tail from the recovered view.
    int start = int(a.pos[0]);
    if (t < start && *(const int *)a.bank <= start + hold)
        return;
    size_t pitch = a.heads * D;
    half * raw = (half *)(a.bank + 16) + slot(t) * pitch;
    for (size_t i = threadIdx.x; i < pitch; i += blockDim.x)
        raw[i] = a.view[t * pitch + i];
}
static __global__ void set_end(Args a) {
    *(int *)a.bank = int(a.pos[0]) + a.n;
}
template <int D, int N> static void run(Args a, int rows, cudaStream_t stream) {
    materialize<D, N><<<dim3(rows / 4, a.heads), 128, 0, stream>>>(a);
    seal<D, N><<<dim3((a.n + block - 1) / block, a.heads), 128, 0, stream>>>(a);
    retain<D><<<prefix + tail, 256, 0, stream>>>(a);
    set_end<<<1, 1, 0, stream>>>(a);
}
static void launch(Args a, int rows, int dim, int bits, cudaStream_t stream) {
#define KV_CASE(D, N)                                                                                                  \
    case 10 * D + N:                                                                                                   \
        run<D, N>(a, rows, stream);                                                                                    \
        break
    switch (10 * dim + bits) {
        KV_CASE(64, 2);
        KV_CASE(64, 3);
        KV_CASE(64, 4);
        KV_CASE(128, 2);
        KV_CASE(128, 3);
        KV_CASE(128, 4);
        KV_CASE(256, 2);
        KV_CASE(256, 3);
        KV_CASE(256, 4);
    default:
        std::abort();
    }
#undef KV_CASE
}
} // namespace kvpack
