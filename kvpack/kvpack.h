// SPDX-License-Identifier: MIT
#pragma once
#include <cstddef>
#include <cstdint>

namespace kvpack {
constexpr int block = 128;
constexpr int prefix = 4;
constexpr int hold = 8;
constexpr int tail = block + 2 * hold;
constexpr int tag = 0x4b565031;

inline size_t bytes(int dim, int heads, int capacity, int bits) {
    size_t raw = size_t(prefix + tail) * heads * dim * 2;
    size_t stride = 4 * dim + 2 * block + (block * dim * bits) / 8;
    return 16 + raw + size_t(capacity / block) * heads * stride;
}
} // namespace kvpack
