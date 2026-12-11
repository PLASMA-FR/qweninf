// Original GGUF blocks and the same floating point reduction order as the
// upstream ggml x86 Q4_K/Q5_K/Q6_K dots. One unpack feeds multiple verifier columns.
#include "ggml-quants.h"
#include <immintrin.h>
#include <cstring>
#include <cstdlib>
#include <type_traits>

extern "C" bool plasma_verify(ggml_tensor *, const void *, size_t, int64_t, int64_t);

#define VERIFY_ISA __attribute__((target("avx2,fma,f16c,avx512f,avx512bw,avx512dq,avx512vnni")))

VERIFY_ISA static inline float sum8(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehdup_ps(a)));
}

template<class Block, int N>
VERIFY_ISA static void verify(const ggml_tensor *w, const char *act, size_t pitch,
                              ggml_tensor *out, int64_t first, int64_t end) {
    constexpr bool five = std::is_same_v<Block, block_q5_K>;
    const int blocks = w->ne[0] / QK_K;
    const __m512i nibble = _mm512_set1_epi8(15);
    for (int64_t r = first; r < end; ++r) {
        const auto *row = reinterpret_cast<const Block *>(static_cast<const char *>(w->data) + r*w->nb[1]);
        __m256 acc[N] = {};
        __m128 correction[N] = {};
        for (int i = 0; i < blocks; ++i) {
            const Block &b = row[i];
            uint32_t meta[3];
            std::memcpy(meta, b.scales, sizeof(meta));
            const uint32_t scale_hi = (meta[2] & 0x0f0f0f0fu) | ((meta[0] >> 2) & 0x30303030u);
            const uint32_t min_hi = ((meta[2] >> 4) & 0x0f0f0f0fu) | ((meta[1] >> 2) & 0x30303030u);
            const __m128i scales = _mm_set_epi32(min_hi, meta[1] & 0x3f3f3f3fu, scale_hi, meta[0] & 0x3f3f3f3fu);
            const __m128i mins = _mm_cvtepu8_epi16(_mm_srli_si128(scales, 8));
            const __m512i replicated = _mm512_broadcast_i32x4(scales);
            __m512i sums[N] = {};
            __m512i high = _mm512_setzero_si512();
            if constexpr (five) {
                const auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qh));
                high = _mm512_broadcast_i64x4(bits);
                high = _mm512_mask_srli_epi16(high, 0xffff0000u, high, 1);
            }
            for (int j = 0; j < 4; ++j) {
                const auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qs + 32*j));
                const auto packed = _mm512_broadcast_i64x4(bits);
                auto codes = _mm512_and_si512(nibble, _mm512_mask_srli_epi16(packed, 0xffff0000u, packed, 4));
                if constexpr (five) {
                    codes = _mm512_or_si512(codes, _mm512_slli_epi16(_mm512_and_si512(high, _mm512_set1_epi8(1)), 4));
                    high = _mm512_srli_epi16(high, 2);
                }
                // Each half has one 32-element scale. Shuffle in zeros for
                // the high bytes of the unsigned six-bit scale values.
                const auto index = _mm512_mask_blend_epi16(0xffff0000u,
                    _mm512_set1_epi16(0x8000 + 2*j), _mm512_set1_epi16(0x8001 + 2*j));
                const auto scale = _mm512_shuffle_epi8(replicated, index);
                for (int t = 0; t < N; ++t) {
                    const auto &y = reinterpret_cast<const block_q8_K *>(act + pitch*t)[i];
                    const auto pairs = _mm512_maddubs_epi16(codes, _mm512_loadu_si512(y.qs + 64*j));
                    sums[t] = _mm512_dpwssd_epi32(sums[t], pairs, scale);
                }
            }
            const float d = _cvtsh_ss(b.d);
            const float dm = _cvtsh_ss(b.dmin);
            for (int t = 0; t < N; ++t) {
                const auto &y = reinterpret_cast<const block_q8_K *>(act + pitch*t)[i];
                const auto dot = _mm256_add_epi32(_mm512_castsi512_si256(sums[t]), _mm512_extracti64x4_epi64(sums[t], 1));
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d*y.d), _mm256_cvtepi32_ps(dot), acc[t]);
                const auto partial = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y.bsums));
                const auto pairs = _mm_hadd_epi16(_mm256_castsi256_si128(partial), _mm256_extracti128_si256(partial, 1));
                auto prod = _mm_madd_epi16(mins, pairs);
                if constexpr (five) {
                    prod = _mm_hadd_epi32(prod, prod);
                    prod = _mm_hadd_epi32(prod, prod);
                    correction[t] = _mm_fmadd_ss(_mm_set_ss(-dm*y.d), _mm_cvtepi32_ps(prod), correction[t]);
                } else {
                    correction[t] = _mm_fmadd_ps(_mm_set1_ps(-dm*y.d), _mm_cvtepi32_ps(prod), correction[t]);
                }
            }
        }
        for (int t = 0; t < N; ++t) {
            auto m = correction[t];
            if constexpr (!five) {
                m = _mm_add_ps(m, _mm_movehl_ps(m, m));
                m = _mm_add_ss(m, _mm_movehdup_ps(m));
            }
            auto *dest = reinterpret_cast<float *>(static_cast<char *>(out->data) + t*out->nb[1]);
            dest[r] = sum8(acc[t]) + _mm_cvtss_f32(m);
        }
    }
}

// Q6_K stores four vectors of high bits in each 32-byte plane. Keep
// unsigned products and apply the same signed offset per accumulator lane
// as ggml using the activation block sums.
template<int N>
VERIFY_ISA static void verify_q6(const ggml_tensor *w, const char *act, size_t pitch,
                                ggml_tensor *out, int64_t first, int64_t end) {
    const int blocks = w->ne[0] / QK_K;
    for (int64_t r = first; r < end; ++r) {
        const auto *row = reinterpret_cast<const block_q6_K *>(static_cast<const char *>(w->data) + r*w->nb[1]);
        __m256 acc[N] = {};
        for (int i = 0; i < blocks; ++i) {
            const auto &b = row[i];
            const auto scale_bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(b.scales));
            const auto scales = _mm256_cvtepi8_epi16(scale_bytes);
            __m512i sums[N] = {};
            for (int j = 0; j < 4; ++j) {
                auto low = _mm512_loadu_si512(b.ql + (j/2)*64);
                if (j % 2) low = _mm512_srli_epi16(low, 4);
                const auto plane = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(b.qh + (j/2)*32));
                auto bits = _mm512_broadcast_i64x4(plane);
                if (j % 2) bits = _mm512_srli_epi16(bits, 4);
                bits = _mm512_mask_srli_epi16(bits, 0xffff0000u, bits, 2);
                const auto high = _mm512_slli_epi16(_mm512_and_si512(bits, _mm512_set1_epi8(3)), 4);
                const auto codes = _mm512_or_si512(high, _mm512_and_si512(low, _mm512_set1_epi8(15)));
                const auto selectors = _mm512_add_epi16(_mm512_set1_epi16(4*j),
                    _mm512_setr_epi64(0, 0, 0x0001000100010001, 0x0001000100010001,
                                     0x0002000200020002, 0x0002000200020002,
                                     0x0003000300030003, 0x0003000300030003));
                const auto scale = _mm512_permutexvar_epi16(selectors, _mm512_castsi256_si512(scales));
                for (int t = 0; t < N; ++t) {
                    const auto &y = reinterpret_cast<const block_q8_K *>(act + pitch*t)[i];
                    const auto pairs = _mm512_maddubs_epi16(codes, _mm512_loadu_si512(y.qs + 64*j));
                    sums[t] = _mm512_dpwssd_epi32(sums[t], pairs, scale);
                }
            }
            for (int t = 0; t < N; ++t) {
                const auto &y = reinterpret_cast<const block_q8_K *>(act + pitch*t)[i];
                const auto partial = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(y.bsums));
                const auto bias = _mm256_slli_epi32(_mm256_madd_epi16(partial, scales), 5);
                auto dot = _mm256_add_epi32(_mm512_castsi512_si256(sums[t]), _mm512_extracti64x4_epi64(sums[t], 1));
                dot = _mm256_sub_epi32(dot, bias);
                acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(b.d)*y.d), _mm256_cvtepi32_ps(dot), acc[t]);
            }
        }
        for (int t = 0; t < N; ++t) {
            auto *dest = reinterpret_cast<float *>(static_cast<char *>(out->data) + t*out->nb[1]);
            dest[r] = sum8(acc[t]);
        }
    }
}

template<class Block, int N>
static void columns(const ggml_tensor *w, const char *act, size_t pitch, ggml_tensor *out, int64_t first, int64_t end) {
    if constexpr (std::is_same_v<Block, block_q6_K>) {
        verify_q6<N>(w, act, pitch, out, first, end);
    } else {
        verify<Block, N>(w, act, pitch, out, first, end);
    }
}

template<class Block>
static void dispatch(const ggml_tensor *w, const char *act, size_t pitch, ggml_tensor *out, int64_t first, int64_t end) {
    switch (out->ne[1]) {
        case 2: return columns<Block, 2>(w, act, pitch, out, first, end);
        case 3: return columns<Block, 3>(w, act, pitch, out, first, end);
        case 4: return columns<Block, 4>(w, act, pitch, out, first, end);
        case 5: return columns<Block, 5>(w, act, pitch, out, first, end);
        case 6: return columns<Block, 6>(w, act, pitch, out, first, end);
    }
}

extern "C" bool plasma_verify(ggml_tensor *out, const void *act, size_t pitch, int64_t first, int64_t end) {
    static const bool enabled = [] {
        const char *mode = std::getenv("PLASMA_VERIFY");
        return mode && std::strcmp(mode, "fused") == 0 && __builtin_cpu_supports("avx512vnni") &&
            __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq") &&
            __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
    }();
    if (!enabled) return false;
    const auto *w = out->src[0];
    if (w->type == GGML_TYPE_Q4_K) {
        dispatch<block_q4_K>(w, static_cast<const char *>(act), pitch, out, first, end);
    } else if (w->type == GGML_TYPE_Q6_K) {
        dispatch<block_q6_K>(w, static_cast<const char *>(act), pitch, out, first, end);
    } else {
        dispatch<block_q5_K>(w, static_cast<const char *>(act), pitch, out, first, end);
    }
    return true;
}
