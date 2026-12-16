#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(_MSC_VER)
#define APLRR_EXPORT extern "C" __declspec(dllexport)
#else
#define APLRR_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace aplrr3 {

// ============================================================================
// Portable 64x64->128 Multiply & 128/64 Divide (MSVC + GCC + Clang safe)
// ============================================================================
static inline uint64_t mul64_add_carry(uint64_t a, uint64_t b, uint64_t add, uint64_t& carry_out) {
#if defined(__SIZEOF_INT128__)
    __uint128_t prod = static_cast<__uint128_t>(a) * b + add + carry_out;
    carry_out = static_cast<uint64_t>(prod >> 64);
    return static_cast<uint64_t>(prod);
#else
    uint64_t a_lo = a & 0xFFFFFFFFULL, a_hi = a >> 32;
    uint64_t b_lo = b & 0xFFFFFFFFULL, b_hi = b >> 32;

    uint64_t p0 = a_lo * b_lo;
    uint64_t p1 = a_lo * b_hi;
    uint64_t p2 = a_hi * b_lo;
    uint64_t p3 = a_hi * b_hi;

    uint64_t lo = p0 + (add & 0xFFFFFFFFULL) + (carry_out & 0xFFFFFFFFULL);
    uint64_t mid = (lo >> 32) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL)
                   + (add >> 32) + (carry_out >> 32);
    uint64_t hi = (mid >> 32) + (p1 >> 32) + (p2 >> 32) + p3;

    carry_out = hi;
    return (lo & 0xFFFFFFFFULL) | (mid << 32);
#endif
}

static inline uint64_t div128_64(uint64_t rem_hi, uint64_t lo, uint64_t div, uint64_t& rem_out) {
#if defined(__SIZEOF_INT128__)
    __uint128_t num = (static_cast<__uint128_t>(rem_hi) << 64) | lo;
    rem_out = static_cast<uint64_t>(num % div);
    return static_cast<uint64_t>(num / div);
#else
    uint64_t q = 0;
    uint64_t r = rem_hi;
    for (int i = 63; i >= 0; --i) {
        r = (r << 1) | ((lo >> i) & 1ULL);
        if (r >= div) {
            r -= div;
            q |= (1ULL << i);
        }
    }
    rem_out = r;
    return q;
#endif
}

static inline int count_leading_zeros64(uint64_t x) {
    if (x == 0) return 64;
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_clzll(x);
#else
    int n = 0;
    if ((x & 0xFFFFFFFF00000000ULL) == 0) { n += 32; x <<= 32; }
    if ((x & 0xFFFF000000000000ULL) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF00000000000000ULL) == 0) { n += 8;  x <<= 8;  }
    if ((x & 0xF000000000000000ULL) == 0) { n += 4;  x <<= 4;  }
    if ((x & 0xC000000000000000ULL) == 0) { n += 2;  x <<= 2;  }
    if ((x & 0x8000000000000000ULL) == 0) { n += 1; }
    return n;
#endif
}

// ============================================================================
// Stack-Allocated Fixed-Capacity BigUint (Zero Heap Allocations)
// ============================================================================
template <size_t MAX_LIMBS>
struct StackBigUint {
    uint64_t limbs[MAX_LIMBS] = {};
    size_t len = 0;

    StackBigUint() = default;
    explicit StackBigUint(uint64_t v) : limbs{} {
        if (v != 0) {
            limbs[0] = v;
            len = 1;
        }
    }

    inline bool is_zero() const { return len == 0; }

    inline void normalize() {
        while (len > 0 && limbs[len - 1] == 0) {
            --len;
        }
    }

    inline void copy_from(const StackBigUint& other) {
        len = other.len;
        if (len > 0) {
            std::memcpy(limbs, other.limbs, len * sizeof(uint64_t));
        }
    }

    inline void mul_add(uint64_t mul, uint64_t add) {
        if (mul == 0) {
            len = 0;
            if (add != 0) {
                limbs[0] = add;
                len = 1;
            }
            return;
        }
        uint64_t carry = 0;
        uint64_t add_term = add;
        for (size_t i = 0; i < len; ++i) {
            limbs[i] = mul64_add_carry(limbs[i], mul, add_term, carry);
            add_term = 0;
        }
        if ((add_term != 0 || carry != 0) && len < MAX_LIMBS) {
            uint64_t sum = add_term + carry;
            limbs[len++] = sum;
            if (sum < add_term && len < MAX_LIMBS) {
                limbs[len++] = 1;
            }
        }
        normalize();
    }

    inline uint64_t div_rem(uint64_t div) {
        uint64_t rem = 0;
        for (size_t i = len; i-- > 0;) {
            limbs[i] = div128_64(rem, limbs[i], div, rem);
        }
        normalize();
        return rem;
    }

    inline void mul_div_into(uint64_t mul, uint64_t div, StackBigUint& out) const {
        if (len == 0 || mul == 0) {
            out.len = 0;
            return;
        }
        out.copy_from(*this);
        out.mul_add(mul, 0);
        out.div_rem(div);
    }

    inline void add_assign(const StackBigUint& other) {
        if (other.len == 0) return;
        size_t n = std::min<size_t>(MAX_LIMBS, std::max(len, other.len));
        if (len < n) {
            std::memset(limbs + len, 0, (n - len) * sizeof(uint64_t));
            len = n;
        }
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t b = (i < other.len) ? other.limbs[i] : 0;
            uint64_t s1 = limbs[i] + b;
            uint64_t c1 = (s1 < limbs[i]) ? 1ULL : 0ULL;
            uint64_t s2 = s1 + carry;
            uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
            limbs[i] = s2;
            carry = c1 + c2;
        }
        if (carry && len < MAX_LIMBS) limbs[len++] = carry;
    }

    inline void sub_assign(const StackBigUint& other) {
        uint64_t borrow = 0;
        for (size_t i = 0; i < len; ++i) {
            uint64_t b = (i < other.len) ? other.limbs[i] : 0;
            uint64_t d1 = limbs[i] - b;
            uint64_t br1 = (limbs[i] < b) ? 1ULL : 0ULL;
            uint64_t d2 = d1 - borrow;
            uint64_t br2 = (d1 < borrow) ? 1ULL : 0ULL;
            limbs[i] = d2;
            borrow = br1 + br2;
        }
        normalize();
    }

    inline bool greater_than(const StackBigUint& other) const {
        if (len != other.len) return len > other.len;
        for (size_t i = len; i-- > 0;) {
            if (limbs[i] != other.limbs[i]) return limbs[i] > other.limbs[i];
        }
        return false;
    }

    inline uint32_t estimate_quotient(const StackBigUint& rank, uint32_t scale) const {
        if (len == 0 || rank.len == 0) return 0;
        if (rank.len + 1 < len) return 0;
        uint64_t w_hi = limbs[len - 1];
        uint64_t w_lo = (len >= 2) ? limbs[len - 2] : 0;
        int lz = count_leading_zeros64(w_hi);
        uint64_t w_top = (lz == 0) ? w_hi : ((w_hi << lz) | (w_lo >> (64 - lz)));
        uint64_t w_63 = w_top >> 1;

        uint64_t r_hi = (rank.len == len) ? rank.limbs[len - 1] : 0;
        uint64_t r_lo = (rank.len == len)
                        ? ((len >= 2) ? rank.limbs[len - 2] : 0)
                        : rank.limbs[len - 2];
        uint64_t r_top = (lz == 0) ? r_hi : ((r_hi << lz) | (r_lo >> (64 - lz)));
        uint64_t r_63 = r_top >> 1;

        uint64_t carry = 0;
        uint64_t prod_lo = mul64_add_carry(r_63, scale, 0, carry);
        uint64_t rem = 0;
        uint64_t est = div128_64(carry, prod_lo, w_63, rem);
        return static_cast<uint32_t>(est);
    }

    std::vector<uint8_t> to_be_bytes() const {
        if (len == 0) return {};
        uint64_t top = limbs[len - 1];
        int top_bytes = 0;
        while (top > 0) {
            top >>= 8;
            ++top_bytes;
        }
        size_t total_bytes = (len - 1) * 8 + static_cast<size_t>(top_bytes);
        std::vector<uint8_t> out(total_bytes);
        for (size_t idx = 0; idx < total_bytes; ++idx) {
            size_t limb_idx = idx / 8;
            size_t shift = (idx % 8) * 8;
            out[total_bytes - 1 - idx] = static_cast<uint8_t>((limbs[limb_idx] >> shift) & 0xFFULL);
        }
        return out;
    }

    static StackBigUint from_be_bytes(const uint8_t* data, size_t byte_len) {
        StackBigUint res;
        if (byte_len == 0) return res;
        size_t num_limbs = std::min<size_t>(MAX_LIMBS, (byte_len + 7) / 8);
        std::memset(res.limbs, 0, num_limbs * sizeof(uint64_t));
        res.len = num_limbs;
        for (size_t idx = 0; idx < byte_len; ++idx) {
            size_t limb_idx = idx / 8;
            if (limb_idx >= MAX_LIMBS) break;
            size_t shift = (idx % 8) * 8;
            res.limbs[limb_idx] |= static_cast<uint64_t>(data[byte_len - 1 - idx]) << shift;
        }
        res.normalize();
        return res;
    }
};

using LeafBigUint = StackBigUint<42>;
using BlockBigUint = StackBigUint<520>;

// ============================================================================
// Overflow-Safe 64-Bit Modular Ring Arithmetic (Supports 8, 16, 24, 32-bit)
// ============================================================================
static inline uint64_t zigzag_encode64(int64_t val) {
    return (val >= 0) ? (static_cast<uint64_t>(val) << 1)
                      : ((static_cast<uint64_t>(-val) << 1) - 1ULL);
}

static inline int64_t zigzag_decode64(uint64_t z) {
    return ((z & 1ULL) == 0ULL) ? static_cast<int64_t>(z >> 1)
                                : -static_cast<int64_t>((z + 1ULL) >> 1);
}

static inline int32_t wrap_signed_byte(int32_t diff) {
    int32_t d = diff & 0xFF;
    return (d >= 128) ? (d - 256) : d;
}

template <int BITS>
static inline int64_t wrap_signed_ring(int64_t diff) {
    constexpr uint64_t MOD = (1ULL << BITS);
    constexpr uint64_t MASK = MOD - 1ULL;
    constexpr int64_t HALF = static_cast<int64_t>(1ULL << (BITS - 1));
    uint64_t u = static_cast<uint64_t>(diff) & MASK;
    int64_t d = static_cast<int64_t>(u);
    return (d >= HALF) ? (d - static_cast<int64_t>(MOD)) : d;
}

// ============================================================================
// Spectral Tap Discovery (8-bit, 16-bit, 24-bit, 32-bit)
// ============================================================================
static std::vector<uint16_t> select_resonant_taps_8b(
    const uint8_t* data, size_t n, int num_taps = 10, int max_lag = 2048,
    size_t row_stride = 0, size_t frame_stride = 0
) {
    if (n <= 1) return {};
    int upper = std::min<int>(max_lag, static_cast<int>(n) - 1);
    std::vector<std::pair<int64_t, int>> scores;
    scores.reserve(upper);
    size_t step = (n <= 16384) ? 1 : (n <= 131072 ? 8 : 32);
    int64_t max_hits = 0;
    size_t sample_count = (n + step - 1) / step;

    for (int lag = 1; lag <= upper; ++lag) {
        int64_t hits = 0;
        size_t ulag = static_cast<size_t>(lag);
        for (size_t i = ulag; i < n; i += step) {
            if (data[i] == data[i - ulag]) ++hits;
            if (i >= 2 * ulag) {
                int32_t curv = wrap_signed_byte(
                    static_cast<int32_t>(data[i]) - 2 * static_cast<int32_t>(data[i - ulag]) + static_cast<int32_t>(data[i - 2 * ulag])
                );
                if (curv >= -1 && curv <= 1) ++hits;
            }
        }
        if (hits > max_hits) max_hits = hits;
        if (lag >= 2) scores.emplace_back(hits, -lag);
    }

    if (row_stride == 0 && frame_stride == 0 && max_hits * 40 < static_cast<int64_t>(sample_count)) {
        uint8_t seen_ctx[8192] = {0};
        size_t ctx_hits = 0;
        size_t probe = std::min<size_t>(n, 16384);
        for (size_t i = 2; i < probe; ++i) {
            uint16_t c = (static_cast<uint16_t>(data[i - 2]) << 8) | data[i - 1];
            uint8_t mask = static_cast<uint8_t>(1U << (c & 7U));
            if (seen_ctx[c >> 3] & mask) ++ctx_hits;
            seen_ctx[c >> 3] |= mask;
        }
        if (ctx_hits * 4 < probe) {
            return {};
        }
    }

    std::sort(scores.rbegin(), scores.rend());
    std::vector<uint16_t> taps;
    for (int b : {1, 2, 3, 4, 8}) {
        if (static_cast<size_t>(b) < n) taps.push_back(static_cast<uint16_t>(b));
    }

    for (int i = 0; i < std::min<int>(num_taps, static_cast<int>(scores.size())); ++i) {
        taps.push_back(static_cast<uint16_t>(-scores[i].second));
    }
    std::sort(taps.begin(), taps.end());
    taps.erase(std::unique(taps.begin(), taps.end()), taps.end());
    if (static_cast<int>(taps.size()) > num_taps) taps.resize(num_taps);
    return taps;
}

template <int BITS>
static std::vector<uint16_t> select_resonant_taps_word(
    const uint32_t* words, size_t nw, int num_taps = 12, int max_lag = 512
) {
    if (nw <= 1) return {};
    int upper = std::min<int>(max_lag, static_cast<int>(nw) - 1);
    std::vector<std::pair<int64_t, int>> scores;
    scores.reserve(upper);
    size_t step = (nw <= 8192) ? 1 : (nw <= 65536 ? 8 : 32);
    int64_t max_hits = 0;
    size_t sample_count = (nw + step - 1) / step;

    constexpr int64_t TOL0 = (BITS == 16) ? 16 : ((BITS == 24) ? 4096 : 64);
    constexpr int64_t TOL2 = (BITS == 16) ? 64 : ((BITS == 24) ? 16384 : 256);

    for (int lag = 1; lag <= upper; ++lag) {
        int64_t hits = 0;
        size_t ulag = static_cast<size_t>(lag);
        for (size_t i = ulag; i < nw; i += step) {
            int64_t d0 = wrap_signed_ring<BITS>(static_cast<int64_t>(words[i]) - static_cast<int64_t>(words[i - ulag]));
            if (d0 >= -TOL0 && d0 <= TOL0) ++hits;
            if (i >= 2 * ulag) {
                int64_t curv = wrap_signed_ring<BITS>(
                    static_cast<int64_t>(words[i]) - 2 * static_cast<int64_t>(words[i - ulag]) + static_cast<int64_t>(words[i - 2 * ulag])
                );
                if (curv >= -TOL2 && curv <= TOL2) ++hits;
            }
        }
        if (hits > max_hits) max_hits = hits;
        if (lag >= 2) scores.emplace_back(hits, -lag);
    }

    if (max_hits * 32 < static_cast<int64_t>(sample_count)) {
        return {};
    }

    std::sort(scores.rbegin(), scores.rend());
    std::vector<uint16_t> taps;
    for (int b : {1, 2, 3, 4, 6}) {
        if (static_cast<size_t>(b) < nw) taps.push_back(static_cast<uint16_t>(b));
    }
    for (int i = 0; i < std::min<int>(num_taps, static_cast<int>(scores.size())); ++i) {
        taps.push_back(static_cast<uint16_t>(-scores[i].second));
    }
    std::sort(taps.begin(), taps.end());
    taps.erase(std::unique(taps.begin(), taps.end()), taps.end());
    if (static_cast<int>(taps.size()) > num_taps) taps.resize(num_taps);
    return taps;
}

// ============================================================================
// LEVEL-9 ENGINE: 2D/3D Spatio-Temporal Image/Video + Cross-Cycle Resonance
// ============================================================================
struct SpatioTemporalCell {
    uint8_t pred = 0;
    uint8_t conf = 0;
};

struct ContextAnchors64 {
    int32_t p[64];
    ContextAnchors64() {
        for (int i = 0; i < 64; ++i) p[i] = -1;
    }
};

struct ContextAnchors2 {
    int32_t p[4] = {-1, -1, -1, -1};
    uint8_t vel = 0;
    uint8_t last_step = 0;
};

struct NdGeometryState {
    size_t row_stride = 0;
    size_t frame_stride = 0;
    size_t ch_stride = 1;
    int32_t coh_left = 0;
    int32_t coh_hvel = 0;
    int32_t coh_top = 0;
    int32_t coh_planar = 0;
    int32_t coh_frame = 0;
    int32_t coh_fvel = 0;
    int32_t coh_fmotion = 0;
};

static inline uint16_t hash_ctx4(const uint8_t* __restrict buf, size_t t) {
    uint32_t w = (static_cast<uint32_t>(buf[t - 4]) << 24)
               | (static_cast<uint32_t>(buf[t - 3]) << 16)
               | (static_cast<uint32_t>(buf[t - 2]) << 8)
               | static_cast<uint32_t>(buf[t - 1]);
    w ^= w >> 16;
    w *= 0x7FEB352DU;
    w ^= w >> 15;
    return static_cast<uint16_t>(w & 0xFFFFU);
}

static inline uint16_t hash_st(uint8_t b2, uint8_t b1, uint8_t prev_cycle_byte) {
    uint32_t w = (static_cast<uint32_t>(b2) << 16)
               | (static_cast<uint32_t>(b1) << 8)
               | static_cast<uint32_t>(prev_cycle_byte);
    w ^= w >> 13;
    w *= 0x85EBCA6BU;
    w ^= w >> 16;
    return static_cast<uint16_t>(w & 0xFFFFU);
}

static inline int32_t eval_nd_st_predictor(
    const uint8_t* __restrict buf,
    size_t t,
    const NdGeometryState& nd,
    const SpatioTemporalCell* __restrict st_table,
    const ContextAnchors64* __restrict ctx4_table,
    const ContextAnchors2* __restrict ctx2_table,
    size_t stride_a,
    int32_t coh_a,
    size_t stride_b,
    int32_t coh_b,
    int32_t& out_conf
) {
    int32_t best_pred = (t >= nd.ch_stride) ? buf[t - nd.ch_stride] : ((t > 0) ? buf[t - 1] : 0);
    int32_t best_conf = 0;

    // 0. Dedicated 2D Image & 3D Video Spatio-Temporal Predictors (arbitrary frame sizes!)
    if ((nd.row_stride > 0 || nd.frame_stride > 0) && t >= nd.ch_stride) {
        if (nd.coh_left > best_conf) {
            best_conf = nd.coh_left;
            best_pred = buf[t - nd.ch_stride];
        }
        if (t >= 2 * nd.ch_stride && nd.coh_hvel > best_conf) {
            best_conf = nd.coh_hvel;
            best_pred = (2 * static_cast<int32_t>(buf[t - nd.ch_stride])
                         - static_cast<int32_t>(buf[t - 2 * nd.ch_stride])) & 0xFF;
        }
    }
    if (nd.frame_stride > 0 && t >= nd.frame_stride) {
        // 3D Co-located Pixel in Previous Frame
        if (nd.coh_frame > best_conf) {
            best_conf = nd.coh_frame;
            best_pred = buf[t - nd.frame_stride];
        }
        // 3D 2-Frame Temporal Velocity: (2*F_{t-1} - F_{t-2}) mod 256
        if (t >= 2 * nd.frame_stride && nd.coh_fvel > best_conf) {
            best_conf = nd.coh_fvel;
            best_pred = (2 * static_cast<int32_t>(buf[t - nd.frame_stride])
                         - static_cast<int32_t>(buf[t - 2 * nd.frame_stride])) & 0xFF;
        }
        // 3D Spatio-Temporal Motion Gradient: (F_{t-1}[x] + F_t[x-ch] - F_{t-1}[x-ch]) mod 256
        if (t >= nd.frame_stride + nd.ch_stride && nd.coh_fmotion > best_conf) {
            best_conf = nd.coh_fmotion;
            best_pred = (static_cast<int32_t>(buf[t - nd.frame_stride])
                         + static_cast<int32_t>(buf[t - nd.ch_stride])
                         - static_cast<int32_t>(buf[t - nd.frame_stride - nd.ch_stride])) & 0xFF;
        }
    }

    if (nd.row_stride > 0 && t >= nd.row_stride) {
        // 2D Top Neighbor
        if (nd.coh_top > best_conf) {
            best_conf = nd.coh_top;
            best_pred = buf[t - nd.row_stride];
        }
        // 2D Planar / Paeth-Ring Gradient: (Left + Top - TopLeft) mod 256
        if (t >= nd.row_stride + nd.ch_stride && nd.coh_planar > best_conf) {
            best_conf = nd.coh_planar;
            best_pred = (static_cast<int32_t>(buf[t - nd.ch_stride])
                         + static_cast<int32_t>(buf[t - nd.row_stride])
                         - static_cast<int32_t>(buf[t - nd.row_stride - nd.ch_stride])) & 0xFF;
        }
    }



    // 1. Spatio-Temporal Cross-Cycle Transition Resonator
    size_t active_cycle = (stride_a > 0 && stride_a <= t)
                          ? stride_a
                          : ((nd.frame_stride > 0 && t >= nd.frame_stride)
                             ? nd.frame_stride
                             : ((nd.row_stride > 0 && t >= nd.row_stride) ? nd.row_stride : 0));

    if (t >= 2 && active_cycle > 0 && active_cycle <= t) {
        uint16_t h_st = hash_st(buf[t - 2], buf[t - 1], buf[t - active_cycle]);
        const SpatioTemporalCell& cell = st_table[h_st];
        if (cell.conf >= 2) {
            int32_t st_conf = 64 + static_cast<int32_t>(cell.conf) * 4;
            if (st_conf > best_conf) {
                best_conf = st_conf;
                best_pred = cell.pred;
            }
            if (best_conf >= 84) {
                out_conf = best_conf;
                return best_pred;
            }
        }
    }

    // 2. Primary & Secondary Hysteresis-Locked Ring Strides
    if (stride_a > 0 && stride_a <= t && coh_a > best_conf) {
        best_conf = coh_a;
        best_pred = buf[t - stride_a];
    }
    if (stride_b > 0 && stride_b <= t && coh_b > best_conf) {
        best_conf = coh_b;
        best_pred = buf[t - stride_b];
    }

    // 3. Order-4 Exact Causal Context Table (64 anchors per 4-byte tuple)
    if (t >= 4) {
        uint16_t h4 = hash_ctx4(buf, t);
        const ContextAnchors64& a4 = ctx4_table[h4];
        for (int idx = 0; idx < 64; ++idx) {
            int32_t p = a4.p[idx];
            if (p < 4) break;
            if (static_cast<size_t>(p) >= t) continue;
            size_t up = static_cast<size_t>(p);
            if (t - up > 262144) break;

            if (buf[t - 1] == buf[up - 1] && buf[t - 2] == buf[up - 2] &&
                buf[t - 3] == buf[up - 3] && buf[t - 4] == buf[up - 4]) {
                int32_t conf = 64 - (idx >> 2);
                if (t >= 6 && up >= 6 && buf[t - 5] == buf[up - 5] && buf[t - 6] == buf[up - 6]) {
                    conf += 14;
                    if (t >= 10 && up >= 10 &&
                        buf[t - 7] == buf[up - 7] && buf[t - 8] == buf[up - 8] &&
                        buf[t - 9] == buf[up - 9] && buf[t - 10] == buf[up - 10]) {
                        conf += 12;
                    }
                }
                if (conf > best_conf) {
                    best_conf = conf;
                    best_pred = buf[up];
                }
                if (best_conf >= 86) break;
            }
        }
    }
    if (best_conf >= 58) {
        out_conf = best_conf;
        return best_pred;
    }

    // 4. Order-2 Fallback Causal Context Table
    if (t >= 2) {
        uint16_t ctx2 = (static_cast<uint16_t>(buf[t - 2]) << 8) | buf[t - 1];
        const ContextAnchors2& a2 = ctx2_table[ctx2];

        for (int idx = 0; idx < 4; ++idx) {
            int32_t p = a2.p[idx];
            if (p < 2) break;
            if (static_cast<size_t>(p) >= t) continue;
            size_t up = static_cast<size_t>(p);
            if (t - up > 262144) break;

            int32_t conf = 16 - idx;
            if (t >= 3 && up >= 3 && buf[t - 3] == buf[up - 3]) {
                conf += 24;
            }
            int32_t cand_pred = (idx == 0 && a2.vel != 0)
                                ? ((static_cast<int32_t>(buf[up]) + a2.vel) & 0xFF)
                                : static_cast<int32_t>(buf[up]);
            if (conf > best_conf) {
                best_conf = conf;
                best_pred = cand_pred;
            }
        }
    }

    out_conf = best_conf;
    return best_pred;
}

static inline void update_nd_st_anchors(
    const uint8_t* __restrict buf,
    size_t t,
    uint8_t actual,
    NdGeometryState& nd,
    SpatioTemporalCell* __restrict st_table,
    ContextAnchors64* __restrict ctx4_table,
    ContextAnchors2* __restrict ctx2_table,
    size_t& stride_a,
    int32_t& coh_a,
    size_t& stride_b,
    int32_t& coh_b
) {
    // 0. Update 2D/3D Spatio-Temporal Geometry Resonators (capped at 72 so exact st_table/ctx4 locks override)
    if ((nd.row_stride > 0 || nd.frame_stride > 0) && t >= nd.ch_stride) {
        int32_t p_l = buf[t - nd.ch_stride];
        int32_t e_l = std::abs(wrap_signed_byte(actual - p_l));
        nd.coh_left = (e_l == 0) ? std::min<int32_t>(66, ((nd.coh_left * 3) >> 2) + 26) : (nd.coh_left >> 1);
        if (t >= 2 * nd.ch_stride) {
            int32_t p_hv = (2 * p_l - static_cast<int32_t>(buf[t - 2 * nd.ch_stride])) & 0xFF;
            int32_t e_hv = std::abs(wrap_signed_byte(actual - p_hv));
            nd.coh_hvel = (e_hv == 0) ? std::min<int32_t>(66, ((nd.coh_hvel * 3) >> 2) + 26) : (nd.coh_hvel >> 1);
        }
    }
    if (nd.frame_stride > 0 && t >= nd.frame_stride) {
        int32_t p_f = buf[t - nd.frame_stride];
        int32_t e_f = std::abs(wrap_signed_byte(actual - p_f));
        nd.coh_frame = (e_f == 0) ? std::min<int32_t>(78, ((nd.coh_frame * 3) >> 2) + 34) : (nd.coh_frame >> 1);

        if (t >= 2 * nd.frame_stride) {
            int32_t p_fv = (2 * p_f - static_cast<int32_t>(buf[t - 2 * nd.frame_stride])) & 0xFF;
            int32_t e_fv = std::abs(wrap_signed_byte(actual - p_fv));
            nd.coh_fvel = (e_fv == 0) ? std::min<int32_t>(78, ((nd.coh_fvel * 3) >> 2) + 34) : (nd.coh_fvel >> 1);
        }

        if (t >= nd.frame_stride + nd.ch_stride) {
            int32_t p_fm = (p_f + static_cast<int32_t>(buf[t - nd.ch_stride])
                            - static_cast<int32_t>(buf[t - nd.frame_stride - nd.ch_stride])) & 0xFF;
            int32_t e_fm = std::abs(wrap_signed_byte(actual - p_fm));
            nd.coh_fmotion = (e_fm == 0) ? std::min<int32_t>(80, ((nd.coh_fmotion * 3) >> 2) + 36) : (nd.coh_fmotion >> 1);
        }
    }

    if (nd.row_stride > 0 && t >= nd.row_stride) {
        int32_t p_top = buf[t - nd.row_stride];
        int32_t e_top = std::abs(wrap_signed_byte(actual - p_top));
        nd.coh_top = (e_top == 0) ? std::min<int32_t>(66, ((nd.coh_top * 3) >> 2) + 26) : (nd.coh_top >> 1);

        if (t >= nd.row_stride + nd.ch_stride) {
            int32_t p_pl = (static_cast<int32_t>(buf[t - nd.ch_stride]) + p_top
                            - static_cast<int32_t>(buf[t - nd.row_stride - nd.ch_stride])) & 0xFF;
            int32_t e_pl = std::abs(wrap_signed_byte(actual - p_pl));
            nd.coh_planar = (e_pl == 0) ? std::min<int32_t>(67, ((nd.coh_planar * 3) >> 2) + 27) : (nd.coh_planar >> 1);
        }
    }

    // 1. Update Spatio-Temporal Cross-Cycle Cell
    size_t active_cycle = (stride_a > 0 && stride_a <= t)
                          ? stride_a
                          : ((nd.frame_stride > 0 && t >= nd.frame_stride)
                             ? nd.frame_stride
                             : ((nd.row_stride > 0 && t >= nd.row_stride) ? nd.row_stride : 0));

    if (t >= 2 && active_cycle > 0 && active_cycle <= t) {
        uint16_t h_st = hash_st(buf[t - 2], buf[t - 1], buf[t - active_cycle]);
        SpatioTemporalCell& cell = st_table[h_st];
        if (cell.pred == actual) {
            if (cell.conf < 8) cell.conf++;
        } else {
            if (cell.conf <= 1) {
                cell.pred = actual;
                cell.conf = 1;
            } else {
                cell.conf--;
            }
        }
    }

    bool a_matched = false;
    if (stride_a > 0 && stride_a <= t) {
        if (buf[t - stride_a] == actual) {
            coh_a = std::min<int32_t>(74, coh_a + 12);
            a_matched = true;
        } else {
            coh_a -= 26;
            if (coh_a <= 0) {
                coh_a = 0;
                stride_a = 0;
            }
        }
    }

    if (stride_b > 0 && stride_b <= t) {
        if (buf[t - stride_b] == actual) {
            coh_b = std::min<int32_t>(74, coh_b + 12);
            if (coh_b > coh_a + 10) {
                std::swap(stride_a, stride_b);
                std::swap(coh_a, coh_b);
                a_matched = true;
            }
        } else {
            coh_b -= 26;
            if (coh_b <= 0) {
                coh_b = 0;
                stride_b = 0;
            }
        }
    }

    if (t >= 4) {
        uint16_t h4 = hash_ctx4(buf, t);
        ContextAnchors64& a4 = ctx4_table[h4];

        if (!a_matched) {
            size_t best_new_stride = 0;
            int best_depth = -1;
            for (int idx = 0; idx < 64; ++idx) {
                int32_t p = a4.p[idx];
                if (p < 4) break;
                if (static_cast<size_t>(p) >= t) continue;
                size_t up = static_cast<size_t>(p);
                if (t - up > 262144) break;

                if (buf[up] == actual &&
                    buf[t - 1] == buf[up - 1] && buf[t - 2] == buf[up - 2] &&
                    buf[t - 3] == buf[up - 3] && buf[t - 4] == buf[up - 4]) {
                    int depth = 1;
                    if (t >= 6 && up >= 6 && buf[t - 5] == buf[up - 5] && buf[t - 6] == buf[up - 6]) depth = 2;
                    if (depth == 2 && t >= 10 && up >= 10 &&
                        buf[t - 7] == buf[up - 7] && buf[t - 8] == buf[up - 8]) depth = 3;
                    if (depth > best_depth) {
                        best_depth = depth;
                        best_new_stride = t - up;
                        if (depth == 3) break;
                    }
                }
            }
            if (best_new_stride > 0 && best_new_stride != stride_a && best_new_stride != stride_b) {
                int32_t init_coh = (best_depth == 3) ? 72 : ((best_depth == 2) ? 66 : 58);
                if (coh_a == 0) {
                    stride_a = best_new_stride;
                    coh_a = init_coh;
                } else {
                    stride_b = best_new_stride;
                    coh_b = init_coh;
                }
            }
        }

        for (int idx = 63; idx > 0; --idx) {
            a4.p[idx] = a4.p[idx - 1];
        }
        a4.p[0] = static_cast<int32_t>(t);
    }

    if (t >= 2) {
        uint16_t ctx2 = (static_cast<uint16_t>(buf[t - 2]) << 8) | buf[t - 1];
        ContextAnchors2& a2 = ctx2_table[ctx2];

        if (a2.p[0] >= 2 && static_cast<size_t>(a2.p[0]) < t) {
            uint8_t step = static_cast<uint8_t>((actual - buf[a2.p[0]]) & 0xFF);
            if (step == a2.last_step && step != 0) {
                a2.vel = step;
            } else if (step == 0) {
                a2.vel = 0;
            }
            a2.last_step = step;
        }

        if (!a_matched && coh_a == 0) {
            for (int idx = 0; idx < 4; ++idx) {
                int32_t p = a2.p[idx];
                if (p < 2) break;
                if (static_cast<size_t>(p) >= t) continue;
                size_t up = static_cast<size_t>(p);
                if (t - up > 262144) break;
                if (buf[up] == actual) {
                    stride_a = t - up;
                    coh_a = 36;
                    break;
                }
            }
        }

        a2.p[3] = a2.p[2];
        a2.p[2] = a2.p[1];
        a2.p[1] = a2.p[0];
        a2.p[0] = static_cast<int32_t>(t);
    }
}

static void aplrr5_byte8_forward(
    const uint8_t* __restrict data, size_t n,
    const std::vector<uint16_t>& taps,
    bool enable_partition,
    size_t row_stride,
    size_t frame_stride,
    std::array<std::vector<uint8_t>, 2>& buckets
) {
    if (n == 0) return;
    size_t k = taps.size();
    if (k == 0 && row_stride == 0 && frame_stride == 0) {
        buckets[0].assign(data, data + n);
        return;
    }

    NdGeometryState nd;
    nd.row_stride = row_stride;
    nd.frame_stride = frame_stride;
    // Auto-infer interleaved channel stride (3 for RGB rows, 1 for planar/grayscale)
    nd.ch_stride = (row_stride > 0 && (row_stride % 3 == 0) && (row_stride % 4 != 0)) ? 3 : 1;

    std::vector<SpatioTemporalCell> st_table(65536);
    std::vector<ContextAnchors64> ctx4_table(65536);
    std::vector<ContextAnchors2> ctx2_table(65536);
    size_t stride_a = 0, stride_b = 0;
    int32_t coh_a = 0, coh_b = 0;

    std::vector<size_t> offsets(k + 1, 0);
    for (size_t idx = 0; idx < k; ++idx) offsets[idx + 1] = offsets[idx] + taps[idx];
    size_t total_ring_slots = offsets[k];

    std::vector<int32_t> coh_0(k, 0), coh_1(k, 0), coh_2(k, 0);
    std::vector<uint16_t> phi_ctr(k, 0);
    std::vector<uint8_t> vel_1(total_ring_slots, 0);
    std::vector<uint8_t> last_step(total_ring_slots, 0);
    std::vector<int32_t> gamma_2(total_ring_slots, 0);

    buckets[0].reserve(n);
    buckets[1].reserve(n / 4 + 64);

    for (size_t t = 0; t < n; ++t) {
        int32_t ctx_conf = 0;
        int32_t best_pred = eval_nd_st_predictor(
            data, t, nd, st_table.data(), ctx4_table.data(), ctx2_table.data(),
            stride_a, coh_a, stride_b, coh_b, ctx_conf
        );
        int32_t best_coh = ctx_conf;

        if (best_coh < 56) {
            for (size_t idx = 0; idx < k; ++idx) {
                size_t d = taps[idx];
                if (d <= t) {
                    size_t slot = offsets[idx] + phi_ctr[idx];
                    int32_t base = data[t - d];
                    if (coh_0[idx] > best_coh) {
                        best_coh = coh_0[idx];
                        best_pred = base;
                    }
                    if (coh_1[idx] > best_coh) {
                        best_coh = coh_1[idx];
                        best_pred = (base + vel_1[slot]) & 0xFF;
                    }
                    if (coh_2[idx] > best_coh) {
                        best_coh = coh_2[idx];
                        best_pred = (base + last_step[slot] + gamma_2[slot]) & 0xFF;
                    }
                }
            }
        }

        int32_t actual = data[t];
        uint8_t z_val = static_cast<uint8_t>(zigzag_encode64(wrap_signed_byte(actual - best_pred)));

        size_t b_id = (enable_partition && best_coh < 30) ? 1 : 0;
        buckets[b_id].push_back(z_val);

        update_nd_st_anchors(
            data, t, static_cast<uint8_t>(actual), nd,
            st_table.data(), ctx4_table.data(), ctx2_table.data(),
            stride_a, coh_a, stride_b, coh_b
        );

        for (size_t idx = 0; idx < k; ++idx) {
            uint16_t d = taps[idx];
            uint16_t p = phi_ctr[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + p;
                int32_t base = data[t - d];

                int32_t err0 = std::abs(wrap_signed_byte(actual - base));
                coh_0[idx] = ((coh_0[idx] * 3) >> 2) + (err0 == 0 ? 32 : (err0 <= 4 ? 8 : 0));

                int32_t pred1 = (base + vel_1[slot]) & 0xFF;
                int32_t err1 = std::abs(wrap_signed_byte(actual - pred1));
                coh_1[idx] = ((coh_1[idx] * 3) >> 2) + (err1 == 0 ? 32 : (err1 <= 4 ? 8 : 0));

                int32_t pred2 = (base + last_step[slot] + gamma_2[slot]) & 0xFF;
                int32_t err2 = std::abs(wrap_signed_byte(actual - pred2));
                coh_2[idx] = ((coh_2[idx] * 3) >> 2) + (err2 == 0 ? 32 : (err2 <= 4 ? 8 : 0));

                uint8_t step = static_cast<uint8_t>((actual - base) & 0xFF);
                int32_t accel = wrap_signed_byte(static_cast<int32_t>(step) - static_cast<int32_t>(last_step[slot]));

                if (step == last_step[slot]) {
                    vel_1[slot] = step;
                } else if (err1 > 2) {
                    vel_1[slot] = 0;
                }

                int32_t g_prev = gamma_2[slot];
                int32_t diff_g = std::abs(accel - g_prev);
                if (diff_g <= 1) {
                    gamma_2[slot] = g_prev;
                } else if (diff_g <= 8) {
                    gamma_2[slot] = (g_prev + accel) >> 1;
                } else {
                    gamma_2[slot] = accel;
                }
                last_step[slot] = step;
            }
            ++p;
            phi_ctr[idx] = (p == d) ? 0 : p;
        }
    }
}

static bool aplrr5_byte8_inverse(
    size_t n,
    const std::vector<uint16_t>& taps,
    bool enable_partition,
    size_t row_stride,
    size_t frame_stride,
    const std::array<std::vector<uint8_t>, 2>& buckets,
    std::vector<uint8_t>& out
) {
    out.resize(n);
    if (n == 0) return true;

    size_t k = taps.size();
    if (k == 0 && row_stride == 0 && frame_stride == 0) {
        if (buckets[0].size() != n) return false;
        std::memcpy(out.data(), buckets[0].data(), n);
        return true;
    }

    NdGeometryState nd;
    nd.row_stride = row_stride;
    nd.frame_stride = frame_stride;
    nd.ch_stride = (row_stride > 0 && (row_stride % 3 == 0) && (row_stride % 4 != 0)) ? 3 : 1;

    std::vector<SpatioTemporalCell> st_table(65536);
    std::vector<ContextAnchors64> ctx4_table(65536);
    std::vector<ContextAnchors2> ctx2_table(65536);
    size_t stride_a = 0, stride_b = 0;
    int32_t coh_a = 0, coh_b = 0;

    std::vector<size_t> offsets(k + 1, 0);
    for (size_t idx = 0; idx < k; ++idx) offsets[idx + 1] = offsets[idx] + taps[idx];
    size_t total_ring_slots = offsets[k];

    std::vector<int32_t> coh_0(k, 0), coh_1(k, 0), coh_2(k, 0);
    std::vector<uint16_t> phi_ctr(k, 0);
    std::vector<uint8_t> vel_1(total_ring_slots, 0);
    std::vector<uint8_t> last_step(total_ring_slots, 0);
    std::vector<int32_t> gamma_2(total_ring_slots, 0);

    uint8_t* __restrict out_ptr = out.data();
    size_t pos[2] = {0, 0};

    for (size_t t = 0; t < n; ++t) {
        int32_t ctx_conf = 0;
        int32_t best_pred = eval_nd_st_predictor(
            out_ptr, t, nd, st_table.data(), ctx4_table.data(), ctx2_table.data(),
            stride_a, coh_a, stride_b, coh_b, ctx_conf
        );
        int32_t best_coh = ctx_conf;

        if (best_coh < 56) {
            for (size_t idx = 0; idx < k; ++idx) {
                size_t d = taps[idx];
                if (d <= t) {
                    size_t slot = offsets[idx] + phi_ctr[idx];
                    int32_t base = out_ptr[t - d];
                    if (coh_0[idx] > best_coh) {
                        best_coh = coh_0[idx];
                        best_pred = base;
                    }
                    if (coh_1[idx] > best_coh) {
                        best_coh = coh_1[idx];
                        best_pred = (base + vel_1[slot]) & 0xFF;
                    }
                    if (coh_2[idx] > best_coh) {
                        best_coh = coh_2[idx];
                        best_pred = (base + last_step[slot] + gamma_2[slot]) & 0xFF;
                    }
                }
            }
        }

        size_t b_id = (enable_partition && best_coh < 30) ? 1 : 0;
        if (pos[b_id] >= buckets[b_id].size()) return false;
        uint8_t z_val = buckets[b_id][pos[b_id]++];
        int32_t actual = (best_pred + static_cast<int32_t>(zigzag_decode64(z_val))) & 0xFF;
        out_ptr[t] = static_cast<uint8_t>(actual);

        update_nd_st_anchors(
            out_ptr, t, static_cast<uint8_t>(actual), nd,
            st_table.data(), ctx4_table.data(), ctx2_table.data(),
            stride_a, coh_a, stride_b, coh_b
        );

        for (size_t idx = 0; idx < k; ++idx) {
            uint16_t d = taps[idx];
            uint16_t p = phi_ctr[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + p;
                int32_t base = out_ptr[t - d];

                int32_t err0 = std::abs(wrap_signed_byte(actual - base));
                coh_0[idx] = ((coh_0[idx] * 3) >> 2) + (err0 == 0 ? 32 : (err0 <= 4 ? 8 : 0));

                int32_t pred1 = (base + vel_1[slot]) & 0xFF;
                int32_t err1 = std::abs(wrap_signed_byte(actual - pred1));
                coh_1[idx] = ((coh_1[idx] * 3) >> 2) + (err1 == 0 ? 32 : (err1 <= 4 ? 8 : 0));

                int32_t pred2 = (base + last_step[slot] + gamma_2[slot]) & 0xFF;
                int32_t err2 = std::abs(wrap_signed_byte(actual - pred2));
                coh_2[idx] = ((coh_2[idx] * 3) >> 2) + (err2 == 0 ? 32 : (err2 <= 4 ? 8 : 0));

                uint8_t step = static_cast<uint8_t>((actual - base) & 0xFF);
                int32_t accel = wrap_signed_byte(static_cast<int32_t>(step) - static_cast<int32_t>(last_step[slot]));

                if (step == last_step[slot]) {
                    vel_1[slot] = step;
                } else if (err1 > 2) {
                    vel_1[slot] = 0;
                }

                int32_t g_prev = gamma_2[slot];
                int32_t diff_g = std::abs(accel - g_prev);
                if (diff_g <= 1) {
                    gamma_2[slot] = g_prev;
                } else if (diff_g <= 8) {
                    gamma_2[slot] = (g_prev + accel) >> 1;
                } else {
                    gamma_2[slot] = accel;
                }
                last_step[slot] = step;
            }
            ++p;
            phi_ctr[idx] = (p == d) ? 0 : p;
        }
    }
    return true;
}

// ============================================================================
// Templated Multi-Byte Word-Ring APLRR-3 Tri-Lock (BITS in {16, 24, 32})
//   - BITS = 16 -> Z_65536      (2 byte-lane streams: b0, b1)
//   - BITS = 24 -> Z_16777216   (3 byte-lane streams: b0, b1, b2)
//   - BITS = 32 -> Z_4294967296 (4 byte-lane streams: b0, b1, b2, b3)
// ============================================================================
template <int BITS, int WBYTES>
static void aplrr3_word_forward(
    const uint32_t* __restrict words, size_t nw,
    const std::vector<uint16_t>& taps,
    bool enable_partition,
    std::array<std::array<std::vector<uint8_t>, 2>, WBYTES>& lane_buckets
) {
    constexpr uint64_t MASK = (1ULL << BITS) - 1ULL;
    constexpr int64_t REW_HI = (BITS == 16) ? 8 : ((BITS == 24) ? 2048 : 16);
    constexpr int64_t REW_LO = (BITS == 16) ? 128 : ((BITS == 24) ? 32768 : 4096);
    constexpr int64_t VEL_TOL = (BITS == 16) ? 4 : ((BITS == 24) ? 1024 : 4);
    constexpr int64_t ERR_RST = (BITS == 16) ? 64 : ((BITS == 24) ? 16384 : 256);
    constexpr int64_t GAM_DB  = (BITS == 16) ? 16 : ((BITS == 24) ? 4096 : 16);
    constexpr int64_t GAM_DMP = (BITS == 16) ? 256 : ((BITS == 24) ? 65536 : 4096);

    size_t k = taps.size();
    if (k == 0) {
        for (int b = 0; b < WBYTES; ++b) lane_buckets[b][0].resize(nw);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t w = words[i];
            for (int b = 0; b < WBYTES; ++b) {
                lane_buckets[b][0][i] = static_cast<uint8_t>((w >> (b * 8)) & 0xFFU);
            }
        }
        return;
    }

    std::vector<size_t> offsets(k + 1, 0);
    for (size_t idx = 0; idx < k; ++idx) offsets[idx + 1] = offsets[idx] + taps[idx];
    size_t total_ring_slots = offsets[k];

    std::vector<int32_t> coh_0(k, 0), coh_1(k, 0), coh_2(k, 0);
    std::vector<uint16_t> phi_ctr(k, 0);
    std::vector<uint32_t> vel_1(total_ring_slots, 0);
    std::vector<uint32_t> last_step(total_ring_slots, 0);
    std::vector<int64_t> gamma_2(total_ring_slots, 0);

    for (int b = 0; b < WBYTES; ++b) {
        lane_buckets[b][0].reserve(nw / 2 + 64);
        lane_buckets[b][1].reserve(nw / 2 + 64);
    }

    for (size_t t = 0; t < nw; ++t) {
        uint64_t best_pred = 0;
        int32_t best_coh = -1;

        for (size_t idx = 0; idx < k; ++idx) {
            size_t d = taps[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + phi_ctr[idx];
                uint64_t base = words[t - d];
                if (coh_0[idx] > best_coh) {
                    best_coh = coh_0[idx];
                    best_pred = base;
                }
                if (coh_1[idx] > best_coh) {
                    best_coh = coh_1[idx];
                    best_pred = (base + vel_1[slot]) & MASK;
                }
                if (coh_2[idx] > best_coh) {
                    best_coh = coh_2[idx];
                    int64_t p2 = static_cast<int64_t>(base) + static_cast<int64_t>(last_step[slot]) + gamma_2[slot];
                    best_pred = static_cast<uint64_t>(p2) & MASK;
                }
            }
        }

        int64_t actual = static_cast<int64_t>(words[t]);
        uint64_t z_val = zigzag_encode64(wrap_signed_ring<BITS>(actual - static_cast<int64_t>(best_pred)));
        size_t part_id = (enable_partition && best_coh < 30) ? 1 : 0;

        for (int b = 0; b < WBYTES; ++b) {
            lane_buckets[b][part_id].push_back(static_cast<uint8_t>((z_val >> (b * 8)) & 0xFFULL));
        }

        for (size_t idx = 0; idx < k; ++idx) {
            uint16_t d = taps[idx];
            uint16_t p = phi_ctr[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + p;
                int64_t base = static_cast<int64_t>(words[t - d]);

                int64_t err0 = std::abs(wrap_signed_ring<BITS>(actual - base));
                coh_0[idx] = ((coh_0[idx] * 3) >> 2) + (err0 <= REW_HI ? 32 : (err0 <= REW_LO ? 8 : 0));

                int64_t pred1 = static_cast<int64_t>((static_cast<uint64_t>(base) + vel_1[slot]) & MASK);
                int64_t err1 = std::abs(wrap_signed_ring<BITS>(actual - pred1));
                coh_1[idx] = ((coh_1[idx] * 3) >> 2) + (err1 <= REW_HI ? 32 : (err1 <= REW_LO ? 8 : 0));

                int64_t pred2 = static_cast<int64_t>(
                    static_cast<uint64_t>(base + static_cast<int64_t>(last_step[slot]) + gamma_2[slot]) & MASK
                );
                int64_t err2 = std::abs(wrap_signed_ring<BITS>(actual - pred2));
                coh_2[idx] = ((coh_2[idx] * 3) >> 2) + (err2 <= REW_HI ? 32 : (err2 <= REW_LO ? 8 : 0));

                uint32_t step = static_cast<uint32_t>(static_cast<uint64_t>(actual - base) & MASK);
                int64_t accel = wrap_signed_ring<BITS>(static_cast<int64_t>(step) - static_cast<int64_t>(last_step[slot]));

                if (std::abs(accel) <= VEL_TOL) {
                    vel_1[slot] = step;
                } else if (err1 > ERR_RST) {
                    vel_1[slot] = 0;
                }

                int64_t g_prev = gamma_2[slot];
                int64_t diff_g = std::abs(accel - g_prev);
                if (diff_g <= GAM_DB) {
                    gamma_2[slot] = g_prev;
                } else if (diff_g <= GAM_DMP) {
                    gamma_2[slot] = (g_prev + accel) >> 1;
                } else {
                    gamma_2[slot] = accel;
                }
                last_step[slot] = step;
            }
            ++p;
            phi_ctr[idx] = (p == d) ? 0 : p;
        }
    }
}

template <int BITS, int WBYTES>
static bool aplrr3_word_inverse(
    size_t nw,
    const std::vector<uint16_t>& taps,
    bool enable_partition,
    const std::array<std::array<std::vector<uint8_t>, 2>, WBYTES>& lane_buckets,
    std::vector<uint32_t>& words_out
) {
    constexpr uint64_t MASK = (1ULL << BITS) - 1ULL;
    constexpr int64_t REW_HI = (BITS == 16) ? 8 : ((BITS == 24) ? 2048 : 16);
    constexpr int64_t REW_LO = (BITS == 16) ? 128 : ((BITS == 24) ? 32768 : 4096);
    constexpr int64_t VEL_TOL = (BITS == 16) ? 4 : ((BITS == 24) ? 1024 : 4);
    constexpr int64_t ERR_RST = (BITS == 16) ? 64 : ((BITS == 24) ? 16384 : 256);
    constexpr int64_t GAM_DB  = (BITS == 16) ? 16 : ((BITS == 24) ? 4096 : 16);
    constexpr int64_t GAM_DMP = (BITS == 16) ? 256 : ((BITS == 24) ? 65536 : 4096);

    words_out.resize(nw);
    if (nw == 0) return true;

    size_t k = taps.size();
    if (k == 0) {
        for (int b = 0; b < WBYTES; ++b) {
            if (lane_buckets[b][0].size() != nw) return false;
        }
        for (size_t i = 0; i < nw; ++i) {
            uint32_t w = 0;
            for (int b = 0; b < WBYTES; ++b) {
                w |= (static_cast<uint32_t>(lane_buckets[b][0][i]) << (b * 8));
            }
            words_out[i] = w;
        }
        return true;
    }

    std::vector<size_t> offsets(k + 1, 0);
    for (size_t idx = 0; idx < k; ++idx) offsets[idx + 1] = offsets[idx] + taps[idx];
    size_t total_ring_slots = offsets[k];

    std::vector<int32_t> coh_0(k, 0), coh_1(k, 0), coh_2(k, 0);
    std::vector<uint16_t> phi_ctr(k, 0);
    std::vector<uint32_t> vel_1(total_ring_slots, 0);
    std::vector<uint32_t> last_step(total_ring_slots, 0);
    std::vector<int64_t> gamma_2(total_ring_slots, 0);

    uint32_t* __restrict w_ptr = words_out.data();
    size_t pos[2] = {0, 0};

    for (size_t t = 0; t < nw; ++t) {
        uint64_t best_pred = 0;
        int32_t best_coh = -1;

        for (size_t idx = 0; idx < k; ++idx) {
            size_t d = taps[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + phi_ctr[idx];
                uint64_t base = w_ptr[t - d];
                if (coh_0[idx] > best_coh) {
                    best_coh = coh_0[idx];
                    best_pred = base;
                }
                if (coh_1[idx] > best_coh) {
                    best_coh = coh_1[idx];
                    best_pred = (base + vel_1[slot]) & MASK;
                }
                if (coh_2[idx] > best_coh) {
                    best_coh = coh_2[idx];
                    int64_t p2 = static_cast<int64_t>(base) + static_cast<int64_t>(last_step[slot]) + gamma_2[slot];
                    best_pred = static_cast<uint64_t>(p2) & MASK;
                }
            }
        }

        size_t part_id = (enable_partition && best_coh < 30) ? 1 : 0;
        uint64_t z_val = 0;
        for (int b = 0; b < WBYTES; ++b) {
            if (pos[part_id] >= lane_buckets[b][part_id].size()) return false;
            z_val |= (static_cast<uint64_t>(lane_buckets[b][part_id][pos[part_id]]) << (b * 8));
        }
        ++pos[part_id];

        int64_t actual = static_cast<int64_t>(
            static_cast<uint64_t>(static_cast<int64_t>(best_pred) + zigzag_decode64(z_val)) & MASK
        );
        w_ptr[t] = static_cast<uint32_t>(actual);

        for (size_t idx = 0; idx < k; ++idx) {
            uint16_t d = taps[idx];
            uint16_t p = phi_ctr[idx];
            if (d <= t) {
                size_t slot = offsets[idx] + p;
                int64_t base = static_cast<int64_t>(w_ptr[t - d]);

                int64_t err0 = std::abs(wrap_signed_ring<BITS>(actual - base));
                coh_0[idx] = ((coh_0[idx] * 3) >> 2) + (err0 <= REW_HI ? 32 : (err0 <= REW_LO ? 8 : 0));

                int64_t pred1 = static_cast<int64_t>((static_cast<uint64_t>(base) + vel_1[slot]) & MASK);
                int64_t err1 = std::abs(wrap_signed_ring<BITS>(actual - pred1));
                coh_1[idx] = ((coh_1[idx] * 3) >> 2) + (err1 <= REW_HI ? 32 : (err1 <= REW_LO ? 8 : 0));

                int64_t pred2 = static_cast<int64_t>(
                    static_cast<uint64_t>(base + static_cast<int64_t>(last_step[slot]) + gamma_2[slot]) & MASK
                );
                int64_t err2 = std::abs(wrap_signed_ring<BITS>(actual - pred2));
                coh_2[idx] = ((coh_2[idx] * 3) >> 2) + (err2 <= REW_HI ? 32 : (err2 <= REW_LO ? 8 : 0));

                uint32_t step = static_cast<uint32_t>(static_cast<uint64_t>(actual - base) & MASK);
                int64_t accel = wrap_signed_ring<BITS>(static_cast<int64_t>(step) - static_cast<int64_t>(last_step[slot]));

                if (std::abs(accel) <= VEL_TOL) {
                    vel_1[slot] = step;
                } else if (err1 > ERR_RST) {
                    vel_1[slot] = 0;
                }

                int64_t g_prev = gamma_2[slot];
                int64_t diff_g = std::abs(accel - g_prev);
                if (diff_g <= GAM_DB) {
                    gamma_2[slot] = g_prev;
                } else if (diff_g <= GAM_DMP) {
                    gamma_2[slot] = (g_prev + accel) >> 1;
                } else {
                    gamma_2[slot] = accel;
                }
                last_step[slot] = step;
            }
            ++p;
            phi_ctr[idx] = (p == d) ? 0 : p;
        }
    }
    return true;
}

// ============================================================================
// Exact Reverse-Horner Mixed-Radix Unpacker
// ============================================================================
struct BatchedRadixUnpacker {
    BlockBigUint acc;

    explicit BatchedRadixUnpacker(const BlockBigUint& b) : acc(b) {}

    inline uint32_t next_digit(uint32_t radix) {
        if (radix <= 1) return 0;
        return static_cast<uint32_t>(acc.div_rem(static_cast<uint64_t>(radix)));
    }
};

// ============================================================================
// H-TCMB-4096/64 + Mode-4 Sparse Binomial-Rank Bijection (up to R <= 255)
// ============================================================================
struct SymCount {
    uint8_t sym;
    uint16_t count;
};

static inline LeafBigUint compute_multinomial_w(const SymCount* active, size_t s) {
    LeafBigUint w(1);
    uint32_t num = 1;
    for (size_t i = 0; i < s; ++i) {
        uint32_t cnt = active[i].count;
        for (uint32_t k = 1; k <= cnt; ++k) {
            w.mul_add(num++, 0);
            w.div_rem(k);
        }
    }
    return w;
}

static inline BlockBigUint compute_binomial_w(uint32_t n, uint32_t r) {
    if (r == 0 || r >= n) return BlockBigUint(1);
    if (r > n - r) r = n - r;
    BlockBigUint w(1);
    for (uint32_t k = 1; k <= r; ++k) {
        w.mul_add(n - r + k, 0);
        w.div_rem(k);
    }
    return w;
}

static std::vector<uint8_t> tcmb_encode_leaf(const uint8_t* seq, size_t m, const SymCount* active, size_t s) {
    if (m == 0 || s <= 1) return {};

    int16_t sym_to_idx[256];
    uint16_t rem_counts[256];
    for (size_t i = 0; i < s; ++i) {
        sym_to_idx[active[i].sym] = static_cast<int16_t>(i);
        rem_counts[i] = active[i].count;
    }

    uint32_t rem_total = static_cast<uint32_t>(m);
    LeafBigUint w = compute_multinomial_w(active, s);
    LeafBigUint rank(0);
    LeafBigUint delta_scratch;

    for (size_t pos = 0; pos < m; ++pos) {
        size_t t_idx = static_cast<size_t>(sym_to_idx[seq[pos]]);
        uint32_t prefix_sum = 0;
        for (size_t idx = 0; idx < t_idx; ++idx) {
            prefix_sum += rem_counts[idx];
        }
        if (prefix_sum > 0) {
            w.mul_div_into(prefix_sum, rem_total, delta_scratch);
            rank.add_assign(delta_scratch);
        }
        uint32_t c_chosen = rem_counts[t_idx];
        w.mul_add(c_chosen, 0);
        w.div_rem(rem_total);
        rem_counts[t_idx]--;
        rem_total--;
    }

    return rank.to_be_bytes();
}

static bool tcmb_decode_leaf(
    size_t m,
    const SymCount* active,
    size_t s,
    const uint8_t* rank_bytes,
    size_t rank_len,
    uint8_t* out
) {
    if (m == 0) return true;
    if (s == 1) {
        std::memset(out, active[0].sym, m);
        return true;
    }

    LeafBigUint rank = LeafBigUint::from_be_bytes(rank_bytes, rank_len);
    uint16_t rem_counts[256];
    uint32_t pref[257];
    pref[0] = 0;
    for (size_t i = 0; i < s; ++i) {
        rem_counts[i] = active[i].count;
        pref[i + 1] = pref[i] + rem_counts[i];
    }

    uint32_t rem_total = static_cast<uint32_t>(m);
    LeafBigUint w = compute_multinomial_w(active, s);
    LeafBigUint probe_rank, prev_rank;

    for (size_t pos = 0; pos < m; ++pos) {
        uint32_t est_cum = w.estimate_quotient(rank, rem_total);
        size_t lo = 0, hi = s;
        while (lo + 1 < hi) {
            size_t mid = (lo + hi) >> 1;
            if (pref[mid] > est_cum) hi = mid;
            else lo = mid;
        }
        while (lo + 1 < s && pref[lo + 1] <= est_cum) ++lo;
        while (lo > 0 && pref[lo] > est_cum) --lo;

        w.mul_div_into(pref[lo], rem_total, probe_rank);
        while (lo > 0 && probe_rank.greater_than(rank)) {
            --lo;
            w.mul_div_into(pref[lo], rem_total, probe_rank);
        }
        while (lo + 1 < s) {
            w.mul_div_into(pref[lo + 1], rem_total, probe_rank);
            if (!probe_rank.greater_than(rank)) {
                ++lo;
            } else {
                break;
            }
        }
        while (lo < s && rem_counts[lo] == 0) ++lo;
        if (lo >= s) return false;

        out[pos] = active[lo].sym;
        if (pref[lo] > 0) {
            w.mul_div_into(pref[lo], rem_total, prev_rank);
            rank.sub_assign(prev_rank);
        }

        uint32_t c = rem_counts[lo];
        w.mul_add(c, 0);
        w.div_rem(rem_total);
        rem_counts[lo]--;
        rem_total--;
        for (size_t j = lo + 1; j <= s; ++j) {
            pref[j]--;
        }
    }
    return true;
}

struct SplitDigit {
    uint16_t val;
    uint16_t radix;
};

static std::vector<uint8_t> pack_mixed_radix_batched(const std::vector<SplitDigit>& digits) {
    BlockBigUint acc(0);
    for (size_t i = digits.size(); i-- > 0;) {
        uint32_t r = digits[i].radix;
        if (r > 1) {
            acc.mul_add(r, digits[i].val);
        }
    }
    return acc.to_be_bytes();
}

static void htcmb_recurse_encode(
    const uint8_t* subseq,
    size_t sub_m,
    const SymCount* sym_counts,
    size_t s,
    size_t leaf_size,
    std::vector<SplitDigit>& split_digits,
    std::vector<std::vector<uint8_t>>& leaf_payloads
) {
    if (sub_m == 0 || s <= 1) return;
    if (sub_m <= leaf_size) {
        leaf_payloads.push_back(tcmb_encode_leaf(subseq, sub_m, sym_counts, s));
        return;
    }

    size_t mid = sub_m / 2;
    uint16_t left_hist[256] = {0};
    for (size_t i = 0; i < mid; ++i) {
        left_hist[subseq[i]]++;
    }

    int32_t rem_l = static_cast<int32_t>(mid);
    int32_t rem_r = static_cast<int32_t>(sub_m - mid);
    SymCount left_counts[256];
    SymCount right_counts[256];
    size_t l_sz = 0, r_sz = 0;

    for (size_t idx = 0; idx < s; ++idx) {
        uint8_t sym = sym_counts[idx].sym;
        int32_t c_tot = sym_counts[idx].count;
        int32_t c_l = 0;
        if (idx + 1 == s) {
            c_l = rem_l;
        } else {
            int32_t low = std::max<int32_t>(0, c_tot - rem_r);
            int32_t high = std::min<int32_t>(c_tot, rem_l);
            int32_t radix = high - low + 1;
            c_l = left_hist[sym];
            if (radix > 1) {
                split_digits.push_back({static_cast<uint16_t>(c_l - low), static_cast<uint16_t>(radix)});
            }
            rem_l -= c_l;
            rem_r -= (c_tot - c_l);
        }
        int32_t c_r = c_tot - c_l;
        if (c_l > 0) left_counts[l_sz++] = {sym, static_cast<uint16_t>(c_l)};
        if (c_r > 0) right_counts[r_sz++] = {sym, static_cast<uint16_t>(c_r)};
    }

    htcmb_recurse_encode(subseq, mid, left_counts, l_sz, leaf_size, split_digits, leaf_payloads);
    htcmb_recurse_encode(subseq + mid, sub_m - mid, right_counts, r_sz, leaf_size, split_digits, leaf_payloads);
}

static bool htcmb_recurse_decode(
    uint8_t* out,
    size_t sub_m,
    const SymCount* sym_counts,
    size_t s,
    size_t leaf_size,
    BatchedRadixUnpacker& unpacker,
    const std::vector<std::pair<const uint8_t*, size_t>>& leaves,
    size_t& leaf_cursor
) {
    if (sub_m == 0) return true;
    if (s == 1) {
        std::memset(out, sym_counts[0].sym, sub_m);
        return true;
    }
    if (sub_m <= leaf_size) {
        if (leaf_cursor >= leaves.size()) return false;
        const auto& lf = leaves[leaf_cursor++];
        return tcmb_decode_leaf(sub_m, sym_counts, s, lf.first, lf.second, out);
    }

    size_t mid = sub_m / 2;
    int32_t rem_l = static_cast<int32_t>(mid);
    int32_t rem_r = static_cast<int32_t>(sub_m - mid);
    SymCount left_counts[256];
    SymCount right_counts[256];
    size_t l_sz = 0, r_sz = 0;

    for (size_t idx = 0; idx < s; ++idx) {
        uint8_t sym = sym_counts[idx].sym;
        int32_t c_tot = sym_counts[idx].count;
        int32_t c_l = 0;
        if (idx + 1 == s) {
            c_l = rem_l;
        } else {
            int32_t low = std::max<int32_t>(0, c_tot - rem_r);
            int32_t high = std::min<int32_t>(c_tot, rem_l);
            uint32_t radix = static_cast<uint32_t>(high - low + 1);
            uint32_t digit = unpacker.next_digit(radix);
            c_l = low + static_cast<int32_t>(digit);
            rem_l -= c_l;
            rem_r -= (c_tot - c_l);
        }
        int32_t c_r = c_tot - c_l;
        if (c_l > 0) left_counts[l_sz++] = {sym, static_cast<uint16_t>(c_l)};
        if (c_r > 0) right_counts[r_sz++] = {sym, static_cast<uint16_t>(c_r)};
    }

    return htcmb_recurse_decode(out, mid, left_counts, l_sz, leaf_size, unpacker, leaves, leaf_cursor)
        && htcmb_recurse_decode(out + mid, sub_m - mid, right_counts, r_sz, leaf_size, unpacker, leaves, leaf_cursor);
}

// ============================================================================
// Parallelized Binary Serialization Helpers (.aplr Wire Format v7)
// ============================================================================
static inline void put_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
}

static inline void put_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
}

static inline uint16_t get_u16_le(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static inline uint32_t get_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

static std::vector<uint8_t> encode_single_htcmb_block(
    const uint8_t* blk, size_t m, size_t leaf_size
) {
    std::vector<uint8_t> out;
    uint16_t hist[256] = {0};
    for (size_t i = 0; i < m; ++i) hist[blk[i]]++;

    SymCount active[256];
    size_t s = 0;
    uint8_t dom_sym = 0;
    uint16_t dom_cnt = 0;
    for (int sym = 0; sym < 256; ++sym) {
        if (hist[sym] > 0) {
            active[s++] = {static_cast<uint8_t>(sym), hist[sym]};
            if (hist[sym] > dom_cnt) {
                dom_cnt = hist[sym];
                dom_sym = static_cast<uint8_t>(sym);
            }
        }
    }

    if (s == 1) {
        out.push_back(1);
        put_u16_le(out, static_cast<uint16_t>(m));
        out.push_back(active[0].sym);
        return out;
    }

    uint32_t r_outliers = static_cast<uint32_t>(m) - dom_cnt;
    if (r_outliers > 0 && r_outliers <= 255 && m >= 128) {
        uint8_t outlier_vals[256];
        size_t o_idx = 0;

        uint32_t rem_n = static_cast<uint32_t>(m);
        uint32_t rem_r = r_outliers;
        BlockBigUint w_binom = compute_binomial_w(rem_n, rem_r);
        BlockBigUint binom_rank(0);
        BlockBigUint delta;

        for (size_t i = 0; i < m; ++i) {
            if (blk[i] == dom_sym) {
                w_binom.mul_add(rem_n - rem_r, 0);
                w_binom.div_rem(rem_n);
                --rem_n;
            } else {
                w_binom.mul_div_into(rem_n - rem_r, rem_n, delta);
                binom_rank.add_assign(delta);
                w_binom.mul_add(rem_r, 0);
                w_binom.div_rem(rem_n);
                --rem_n;
                --rem_r;
                outlier_vals[o_idx++] = blk[i];
            }
        }

        std::vector<uint8_t> binom_bytes = binom_rank.to_be_bytes();
        SymCount out_active[256];
        size_t out_s = 0;
        for (size_t i = 0; i < s; ++i) {
            if (active[i].sym != dom_sym) {
                out_active[out_s++] = active[i];
            }
        }
        std::vector<uint8_t> out_rank_bytes = tcmb_encode_leaf(outlier_vals, r_outliers, out_active, out_s);

        out.push_back(4);
        put_u16_le(out, static_cast<uint16_t>(m));
        out.push_back(dom_sym);
        out.push_back(static_cast<uint8_t>(r_outliers));
        out.push_back(static_cast<uint8_t>(out_s));
        for (size_t i = 0; i < out_s; ++i) {
            out.push_back(out_active[i].sym);
            out.push_back(static_cast<uint8_t>(out_active[i].count));
        }
        put_u16_le(out, static_cast<uint16_t>(binom_bytes.size()));
        out.insert(out.end(), binom_bytes.begin(), binom_bytes.end());
        out.push_back(static_cast<uint8_t>(out_rank_bytes.size()));
        out.insert(out.end(), out_rank_bytes.begin(), out_rank_bytes.end());
        return out;
    }

    if (s >= 220 && m >= 512) {
        if (static_cast<size_t>(dom_cnt) * 64 < m) {
            out.push_back(2);
            put_u16_le(out, static_cast<uint16_t>(m));
            out.insert(out.end(), blk, blk + m);
            return out;
        }
    }

    std::vector<SplitDigit> split_digits;
    std::vector<std::vector<uint8_t>> leaf_payloads;
    htcmb_recurse_encode(blk, m, active, s, leaf_size, split_digits, leaf_payloads);
    std::vector<uint8_t> split_bytes = pack_mixed_radix_batched(split_digits);

    size_t hdr_bytes = 5 + s * 3 + 2 + 2;
    size_t leaves_bytes = leaf_payloads.size();
    for (const auto& lp : leaf_payloads) leaves_bytes += lp.size();
    size_t total_coded = hdr_bytes + split_bytes.size() + leaves_bytes;

    if (total_coded >= (3 + m)) {
        out.push_back(2);
        put_u16_le(out, static_cast<uint16_t>(m));
        out.insert(out.end(), blk, blk + m);
    } else {
        out.reserve(total_coded);
        out.push_back(3);
        put_u16_le(out, static_cast<uint16_t>(m));
        put_u16_le(out, static_cast<uint16_t>(s));
        for (size_t i = 0; i < s; ++i) {
            out.push_back(active[i].sym);
            put_u16_le(out, active[i].count);
        }
        put_u16_le(out, static_cast<uint16_t>(split_bytes.size()));
        out.insert(out.end(), split_bytes.begin(), split_bytes.end());
        put_u16_le(out, static_cast<uint16_t>(leaf_payloads.size()));
        for (const auto& lp : leaf_payloads) {
            out.push_back(static_cast<uint8_t>(lp.size()));
            out.insert(out.end(), lp.begin(), lp.end());
        }
    }
    return out;
}

static void serialize_htcmb_stream(
    const std::vector<uint8_t>& seq,
    size_t block_size,
    size_t leaf_size,
    std::vector<uint8_t>& out
) {
    put_u32_le(out, static_cast<uint32_t>(seq.size()));
    uint32_t num_blocks = static_cast<uint32_t>((seq.size() + block_size - 1) / block_size);
    put_u32_le(out, num_blocks);
    if (num_blocks == 0) return;

    std::vector<std::vector<uint8_t>> encoded_blocks(num_blocks);

    #pragma omp parallel for schedule(dynamic, 1) if(num_blocks >= 4)
    for (int64_t b = 0; b < static_cast<int64_t>(num_blocks); ++b) {
        size_t off = static_cast<size_t>(b) * block_size;
        size_t m = std::min(block_size, seq.size() - off);
        encoded_blocks[b] = encode_single_htcmb_block(seq.data() + off, m, leaf_size);
    }

    for (uint32_t b = 0; b < num_blocks; ++b) {
        out.insert(out.end(), encoded_blocks[b].begin(), encoded_blocks[b].end());
    }
}

struct BlockSpan {
    size_t block_offset;
    size_t write_offset;
    uint16_t m;
};

static bool deserialize_htcmb_stream(
    const uint8_t* src, size_t src_len, size_t& cursor,
    size_t leaf_size,
    std::vector<uint8_t>& seq_out
) {
    if (cursor + 8 > src_len) return false;
    uint32_t total_elems = get_u32_le(src + cursor);
    cursor += 4;
    uint32_t num_blocks = get_u32_le(src + cursor);
    cursor += 4;

    seq_out.resize(total_elems);
    if (num_blocks == 0) return total_elems == 0;

    std::vector<BlockSpan> spans(num_blocks);
    size_t write_pos = 0;

    for (uint32_t b = 0; b < num_blocks; ++b) {
        if (cursor + 3 > src_len) return false;
        spans[b].block_offset = cursor;
        spans[b].write_offset = write_pos;

        uint8_t mode = src[cursor++];
        uint16_t m = get_u16_le(src + cursor);
        cursor += 2;
        spans[b].m = m;
        if (write_pos + m > total_elems) return false;
        write_pos += m;

        if (mode == 1) {
            if (cursor + 1 > src_len) return false;
            cursor += 1;
        } else if (mode == 2) {
            if (cursor + m > src_len) return false;
            cursor += m;
        } else if (mode == 3) {
            if (cursor + 2 > src_len) return false;
            uint16_t num_active = get_u16_le(src + cursor);
            cursor += 2;
            if (num_active > 256 || cursor + static_cast<size_t>(num_active) * 3 + 2 > src_len) return false;
            cursor += static_cast<size_t>(num_active) * 3;

            uint16_t split_len = get_u16_le(src + cursor);
            cursor += 2;
            if (cursor + split_len + 2 > src_len) return false;
            cursor += split_len;

            uint16_t num_leaves = get_u16_le(src + cursor);
            cursor += 2;
            for (uint16_t i = 0; i < num_leaves; ++i) {
                if (cursor + 1 > src_len) return false;
                uint8_t lf_len = src[cursor++];
                if (cursor + lf_len > src_len) return false;
                cursor += lf_len;
            }
        } else if (mode == 4) {
            if (cursor + 3 > src_len) return false;
            cursor += 1;
            uint8_t r_outliers = src[cursor++];
            uint8_t out_s = src[cursor++];
            if (cursor + static_cast<size_t>(out_s) * 2 + 2 > src_len) return false;
            (void)r_outliers;
            cursor += static_cast<size_t>(out_s) * 2;
            uint16_t binom_len = get_u16_le(src + cursor);
            cursor += 2;
            if (cursor + binom_len + 1 > src_len) return false;
            cursor += binom_len;
            uint8_t out_rank_len = src[cursor++];
            if (cursor + out_rank_len > src_len) return false;
            cursor += out_rank_len;
        } else {
            return false;
        }
    }
    if (write_pos != total_elems) return false;

    bool all_ok = true;
    #pragma omp parallel for schedule(dynamic, 1) reduction(&&:all_ok) if(num_blocks >= 4)
    for (int64_t b = 0; b < static_cast<int64_t>(num_blocks); ++b) {
        size_t p = spans[b].block_offset;
        uint8_t mode = src[p++];
        uint16_t m = get_u16_le(src + p);
        p += 2;
        uint8_t* dst = seq_out.data() + spans[b].write_offset;

        if (mode == 1) {
            std::memset(dst, src[p], m);
        } else if (mode == 2) {
            std::memcpy(dst, src + p, m);
        } else if (mode == 4) {
            uint8_t dom_sym = src[p++];
            uint8_t r_outliers = src[p++];
            uint8_t out_s = src[p++];
            SymCount out_active[256];
            for (uint8_t i = 0; i < out_s; ++i) {
                out_active[i].sym = src[p++];
                out_active[i].count = src[p++];
            }
            uint16_t binom_len = get_u16_le(src + p);
            p += 2;
            BlockBigUint binom_rank = BlockBigUint::from_be_bytes(src + p, binom_len);
            p += binom_len;
            uint8_t out_rank_len = src[p++];

            uint8_t outlier_vals[256];
            if (!tcmb_decode_leaf(r_outliers, out_active, out_s, src + p, out_rank_len, outlier_vals)) {
                all_ok = false;
                continue;
            }

            uint32_t rem_n = m;
            uint32_t rem_r = r_outliers;
            BlockBigUint w_binom = compute_binomial_w(rem_n, rem_r);
            BlockBigUint zero_branch_w;
            size_t o_idx = 0;

            for (uint16_t i = 0; i < m; ++i) {
                if (rem_r == 0) {
                    dst[i] = dom_sym;
                    --rem_n;
                } else if (rem_r == rem_n) {
                    dst[i] = outlier_vals[o_idx++];
                    --rem_n;
                    --rem_r;
                } else {
                    w_binom.mul_div_into(rem_n - rem_r, rem_n, zero_branch_w);
                    if (zero_branch_w.greater_than(binom_rank)) {
                        dst[i] = dom_sym;
                        w_binom.copy_from(zero_branch_w);
                        --rem_n;
                    } else {
                        binom_rank.sub_assign(zero_branch_w);
                        dst[i] = outlier_vals[o_idx++];
                        w_binom.mul_add(rem_r, 0);
                        w_binom.div_rem(rem_n);
                        --rem_n;
                        --rem_r;
                    }
                }
            }
        } else {
            uint16_t num_active = get_u16_le(src + p);
            p += 2;
            SymCount active[256];
            for (uint16_t i = 0; i < num_active; ++i) {
                active[i].sym = src[p++];
                active[i].count = get_u16_le(src + p);
                p += 2;
            }
            uint16_t split_len = get_u16_le(src + p);
            p += 2;
            BatchedRadixUnpacker unpacker(BlockBigUint::from_be_bytes(src + p, split_len));
            p += split_len;

            uint16_t num_leaves = get_u16_le(src + p);
            p += 2;
            std::vector<std::pair<const uint8_t*, size_t>> leaves;
            leaves.reserve(num_leaves);
            for (uint16_t i = 0; i < num_leaves; ++i) {
                uint8_t lf_len = src[p++];
                leaves.emplace_back(src + p, lf_len);
                p += lf_len;
            }
            size_t leaf_cursor = 0;
            if (!htcmb_recurse_decode(dst, m, active, num_active, leaf_size, unpacker, leaves, leaf_cursor)) {
                all_ok = false;
            }
        }
    }
    return all_ok;
}

// ring_bits in {8, 16, 24, 32}
static std::vector<uint8_t> build_candidate_frame(
    const uint8_t* data, size_t n,
    int ring_bits,
    bool enable_partition,
    int num_taps,
    size_t row_stride,
    size_t frame_stride,
    size_t block_size,
    size_t leaf_size
) {
    std::vector<uint8_t> frame;
    frame.reserve(n / 2 + 256);

    uint8_t ring_code = 0;
    size_t wbytes = 1;
    if (ring_bits == 16) { ring_code = 1; wbytes = 2; }
    else if (ring_bits == 24) { ring_code = 2; wbytes = 3; }
    else if (ring_bits == 32) { ring_code = 3; wbytes = 4; }

    if (ring_code != 0) {
        row_stride = 0;
        frame_stride = 0;
    }

    size_t nw = n / wbytes;
    uint8_t tail_len = static_cast<uint8_t>(n % wbytes);
    bool has_nd = (row_stride > 0 || frame_stride > 0);

    uint8_t flags = ring_code
                  | (enable_partition ? 0x04 : 0x00)
                  | (has_nd ? 0x08 : 0x00)
                  | ((tail_len & 0x03U) << 4);

    // Wire Format v7 Header: "APLR" (4B) + 0x07 (1B) + flags (1B) + orig_size (4B)
    frame.insert(frame.end(), {'A', 'P', 'L', 'R'});
    frame.push_back(0x07);
    frame.push_back(flags);
    put_u32_le(frame, static_cast<uint32_t>(n));

    if (has_nd) {
        put_u32_le(frame, static_cast<uint32_t>(row_stride));
        put_u32_le(frame, static_cast<uint32_t>(frame_stride));
    }

    if (ring_bits == 8) {
        auto taps = select_resonant_taps_8b(data, n, num_taps, 2048, row_stride, frame_stride);
        if (taps.empty() && !has_nd) enable_partition = false;
        frame[5] = ring_code | (enable_partition ? 0x04 : 0x00) | (has_nd ? 0x08 : 0x00);
        size_t num_streams = enable_partition ? 2 : 1;

        frame.push_back(static_cast<uint8_t>(taps.size()));
        for (uint16_t tp : taps) put_u16_le(frame, tp);

        std::array<std::vector<uint8_t>, 2> buckets;
        aplrr5_byte8_forward(data, n, taps, enable_partition, row_stride, frame_stride, buckets);
        for (size_t s = 0; s < num_streams; ++s) {
            serialize_htcmb_stream(buckets[s], block_size, leaf_size, frame);
        }
    } else {
        std::vector<uint32_t> words(nw);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t w = 0;
            for (size_t b = 0; b < wbytes; ++b) {
                w |= (static_cast<uint32_t>(data[i * wbytes + b]) << (b * 8));
            }
            words[i] = w;
        }

        std::vector<uint16_t> taps;
        if (ring_bits == 16) taps = select_resonant_taps_word<16>(words.data(), nw, num_taps, 512);
        else if (ring_bits == 24) taps = select_resonant_taps_word<24>(words.data(), nw, num_taps, 512);
        else taps = select_resonant_taps_word<32>(words.data(), nw, num_taps, 512);

        if (taps.empty()) enable_partition = false;
        frame[5] = ring_code | (enable_partition ? 0x04 : 0x00) | ((tail_len & 0x03U) << 4);
        size_t num_streams = enable_partition ? 2 : 1;

        frame.push_back(static_cast<uint8_t>(taps.size()));
        for (uint16_t tp : taps) put_u16_le(frame, tp);
        for (uint8_t tb = 0; tb < tail_len; ++tb) {
            frame.push_back(data[nw * wbytes + tb]);
        }

        if (ring_bits == 16) {
            std::array<std::array<std::vector<uint8_t>, 2>, 2> lanes;
            aplrr3_word_forward<16, 2>(words.data(), nw, taps, enable_partition, lanes);
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 2; ++b) serialize_htcmb_stream(lanes[b][s], block_size, leaf_size, frame);
            }
        } else if (ring_bits == 24) {
            std::array<std::array<std::vector<uint8_t>, 2>, 3> lanes;
            aplrr3_word_forward<24, 3>(words.data(), nw, taps, enable_partition, lanes);
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 3; ++b) serialize_htcmb_stream(lanes[b][s], block_size, leaf_size, frame);
            }
        } else {
            std::array<std::array<std::vector<uint8_t>, 2>, 4> lanes;
            aplrr3_word_forward<32, 4>(words.data(), nw, taps, enable_partition, lanes);
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 4; ++b) serialize_htcmb_stream(lanes[b][s], block_size, leaf_size, frame);
            }
        }
    }
    return frame;
}

}  // namespace aplrr3

// ============================================================================
// C ABI Exports for Python ctypes / FFI
// ============================================================================
APLRR_EXPORT void aplrr3_free_buffer(uint8_t* ptr) {
    delete[] ptr;
}

// Extended N-D + Multi-Ring entry point (ring_mode in {0, 8, 16, 24, 32})
APLRR_EXPORT int32_t aplrr3_compress_nd(
    const uint8_t* src,
    size_t src_len,
    int32_t ring_mode,
    int32_t num_taps,
    int32_t fast_mode,
    uint32_t row_stride,
    uint32_t frame_stride,
    uint8_t** dst_out,
    size_t* dst_len_out,
    int32_t* chosen_ring_out
) {
    if (!dst_out || !dst_len_out) return -1;
    std::vector<uint8_t> best_frame;
    int32_t best_ring = 8;
    constexpr size_t BLK = 4096;
    constexpr size_t LEAF = 64;

    auto try_candidate = [&](int r_bits, bool part) {
        auto cand = aplrr3::build_candidate_frame(
            src, src_len, r_bits, part, num_taps, row_stride, frame_stride, BLK, LEAF
        );
        if (best_frame.empty() || cand.size() < best_frame.size()) {
            best_frame = std::move(cand);
            best_ring = r_bits;
        }
    };

    if (row_stride > 0 || frame_stride > 0) {
        try_candidate(8, true);
        if (!fast_mode) try_candidate(8, false);
        // Also evaluate 1D fallback (0, 0) so N-D mode is strictly >= 1D compression
        auto cand_1d = aplrr3::build_candidate_frame(src, src_len, 8, true, num_taps, 0, 0, BLK, LEAF);
        if (cand_1d.size() < best_frame.size()) {
            best_frame = std::move(cand_1d);
            best_ring = 8;
        }
    } else if (ring_mode == 8) {
        try_candidate(8, true);
        if (!fast_mode) try_candidate(8, false);
    } else if (ring_mode == 16 || ring_mode == 24 || ring_mode == 32) {
        int min_bytes = (ring_mode / 8) * 2;
        if (src_len >= static_cast<size_t>(min_bytes)) {
            try_candidate(ring_mode, true);
            if (!fast_mode) try_candidate(ring_mode, false);
        } else {
            try_candidate(8, true);
        }
    } else {
        // ring_mode == 0 (auto-select across 8, 16, 24, 32-bit rings)
        if (fast_mode != 0 && src_len >= 64) {
            size_t probe_len = std::min<size_t>(src_len, 16384);
            int best_probe_ring = 8;
            size_t best_probe_sz = SIZE_MAX;
            for (int r_bits : {8, 16, 24, 32}) {
                auto p = aplrr3::build_candidate_frame(
                    src, probe_len, r_bits, true, num_taps, 0, 0, BLK, LEAF
                );
                if (p.size() + (r_bits == 8 ? 0 : 24) < best_probe_sz) {
                    best_probe_sz = p.size();
                    best_probe_ring = r_bits;
                }
            }
            try_candidate(best_probe_ring, true);
        } else {
            for (int r_bits : {8, 16, 24, 32}) {
                if (r_bits == 8 || src_len >= static_cast<size_t>((r_bits / 8) * 2)) {
                    try_candidate(r_bits, true);
                    if (!fast_mode) try_candidate(r_bits, false);
                }
            }
        }
    }

    uint8_t* out_buf = new uint8_t[best_frame.size()];
    std::memcpy(out_buf, best_frame.data(), best_frame.size());
    *dst_out = out_buf;
    *dst_len_out = best_frame.size();
    if (chosen_ring_out) *chosen_ring_out = best_ring;
    return 0;
}

// Backward-compatible 1D C ABI wrapper
APLRR_EXPORT int32_t aplrr3_compress(
    const uint8_t* src,
    size_t src_len,
    int32_t ring_mode,
    int32_t num_taps,
    int32_t fast_mode,
    uint8_t** dst_out,
    size_t* dst_len_out,
    int32_t* chosen_ring_out
) {
    return aplrr3_compress_nd(
        src, src_len, ring_mode, num_taps, fast_mode, 0, 0, dst_out, dst_len_out, chosen_ring_out
    );
}

APLRR_EXPORT int32_t aplrr3_decompress(
    const uint8_t* src,
    size_t src_len,
    uint8_t** dst_out,
    size_t* dst_len_out
) {
    if (!src || src_len < 11 || !dst_out || !dst_len_out) return -1;
    if (src[0] != 'A' || src[1] != 'P' || src[2] != 'L' || src[3] != 'R' || src[4] != 0x07) {
        return -2;
    }

    constexpr size_t LEAF = 64;
    uint8_t flags = src[5];
    uint8_t ring_code = flags & 0x03U;
    bool enable_partition = (flags & 0x04U) != 0;
    bool has_nd = (flags & 0x08U) != 0;
    uint8_t tail_len = (flags >> 4) & 0x03U;
    uint32_t orig_size = aplrr3::get_u32_le(src + 6);

    size_t cursor = 10;
    size_t row_stride = 0;
    size_t frame_stride = 0;
    if (has_nd) {
        if (cursor + 8 > src_len) return -3;
        row_stride = aplrr3::get_u32_le(src + cursor);
        cursor += 4;
        frame_stride = aplrr3::get_u32_le(src + cursor);
        cursor += 4;
    }

    if (cursor + 1 > src_len) return -4;
    uint8_t num_taps = src[cursor++];
    if (cursor + static_cast<size_t>(num_taps) * 2 > src_len) return -5;

    std::vector<uint16_t> taps(num_taps);
    for (uint8_t i = 0; i < num_taps; ++i) {
        taps[i] = aplrr3::get_u16_le(src + cursor);
        cursor += 2;
    }

    uint8_t tail_bytes[4] = {0, 0, 0, 0};
    if (tail_len > 0) {
        if (cursor + tail_len > src_len) return -6;
        for (uint8_t tb = 0; tb < tail_len; ++tb) tail_bytes[tb] = src[cursor++];
    }

    size_t num_streams = enable_partition ? 2 : 1;
    std::vector<uint8_t> restored;

    if (ring_code == 0) {
        std::array<std::vector<uint8_t>, 2> buckets;
        for (size_t s = 0; s < num_streams; ++s) {
            if (!aplrr3::deserialize_htcmb_stream(src, src_len, cursor, LEAF, buckets[s])) {
                return -7;
            }
        }
        if (!aplrr3::aplrr5_byte8_inverse(orig_size, taps, enable_partition, row_stride, frame_stride, buckets, restored)) {
            return -8;
        }
    } else {
        size_t wbytes = static_cast<size_t>(ring_code) + 1;  // 1->2B, 2->3B, 3->4B
        size_t nw = orig_size / wbytes;
        std::vector<uint32_t> words;

        if (wbytes == 2) {
            std::array<std::array<std::vector<uint8_t>, 2>, 2> lanes;
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 2; ++b) {
                    if (!aplrr3::deserialize_htcmb_stream(src, src_len, cursor, LEAF, lanes[b][s])) return -9;
                }
            }
            if (!aplrr3::aplrr3_word_inverse<16, 2>(nw, taps, enable_partition, lanes, words)) return -10;
        } else if (wbytes == 3) {
            std::array<std::array<std::vector<uint8_t>, 2>, 3> lanes;
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 3; ++b) {
                    if (!aplrr3::deserialize_htcmb_stream(src, src_len, cursor, LEAF, lanes[b][s])) return -11;
                }
            }
            if (!aplrr3::aplrr3_word_inverse<24, 3>(nw, taps, enable_partition, lanes, words)) return -12;
        } else {
            std::array<std::array<std::vector<uint8_t>, 2>, 4> lanes;
            for (size_t s = 0; s < num_streams; ++s) {
                for (int b = 0; b < 4; ++b) {
                    if (!aplrr3::deserialize_htcmb_stream(src, src_len, cursor, LEAF, lanes[b][s])) return -13;
                }
            }
            if (!aplrr3::aplrr3_word_inverse<32, 4>(nw, taps, enable_partition, lanes, words)) return -14;
        }

        restored.resize(orig_size);
        for (size_t i = 0; i < nw; ++i) {
            uint32_t w = words[i];
            for (size_t b = 0; b < wbytes; ++b) {
                restored[i * wbytes + b] = static_cast<uint8_t>((w >> (b * 8)) & 0xFFU);
            }
        }
        for (uint8_t tb = 0; tb < tail_len; ++tb) {
            restored[nw * wbytes + tb] = tail_bytes[tb];
        }
    }

    uint8_t* out_buf = new uint8_t[restored.size() + 1];
    if (!restored.empty()) {
        std::memcpy(out_buf, restored.data(), restored.size());
    }
    *dst_out = out_buf;
    *dst_len_out = restored.size();
    return 0;
}
