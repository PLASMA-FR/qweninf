/* Two 32-weight subblocks per iteration, with a single 64-byte VNNI dot.
 * The final eight float lanes retain ggml's block accumulation order. */
#include <immintrin.h>

__attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq,avx2,f16c,fma,avx512vbmi")))
static float plasma_dot_vnni(const block_iq2_xxs *x, const block_q8_K *y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m512i low = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i high = _mm512_loadu_si512(ksigns_iq2xs + 64);
    // Four 7-bit indices start at bits 32, 39, 46 and 53 in each
    // packed word. VPERMI2B ignores bit seven and looks up all 32 masks
    // across two registers instead of gathering expanded sign vectors.
    const __m512i shifts = _mm512_set1_epi64(0x00000000352e2720LL);
    const __m512i zero = _mm512_setzero_si512();
    for (int b = 0; b < nb; ++b) {
        __m512i sum = zero;
        const __m512i packed = _mm512_loadu_si512(x[b].qs);
        const __m512i indices = _mm512_multishift_epi64_epi8(shifts, packed);
        const __m512i lookup = _mm512_permutex2var_epi8(low, indices, high);
        uint32_t masks[8];
        _mm256_storeu_si256((__m256i *) masks, _mm512_cvtepi64_epi32(lookup));
        for (int pair = 0; pair < 4; ++pair) {
            const uint8_t *id = (const uint8_t *)(x[b].qs + 8*pair);
            const __m512i grid = _mm512_set_epi64(iq2xxs_grid[id[11]], iq2xxs_grid[id[10]],
                iq2xxs_grid[id[9]], iq2xxs_grid[id[8]], iq2xxs_grid[id[3]], iq2xxs_grid[id[2]],
                iq2xxs_grid[id[1]], iq2xxs_grid[id[0]]);
            uint64_t mask;
            memcpy(&mask, masks + 2*pair, sizeof(mask));
            const __m512i q = _mm512_loadu_si512(y[b].qs + pair*64);
            const __m512i signed_q = _mm512_mask_sub_epi8(q, mask, zero, q);
            const __m512i products = _mm512_maddubs_epi16(grid, signed_q);
            const __m512i scale = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi16(1 + 2*(id[7] >> 4)),
                _mm512_set1_epi16(1 + 2*(id[15] >> 4)));
            sum = _mm512_dpwssd_epi32(sum, products, scale);
        }
        const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b].d) * y[b].d), _mm256_cvtepi32_ps(lanes), acc);
    }
    return 0.125f * hsum_float_8(acc);
}

static int plasma_vnni;
__attribute__((constructor))
static void plasma_choose_dot(void) {
    const char *mode = getenv("PLASMA_DOT");
    __builtin_cpu_init();
    plasma_vnni = mode && strcmp(mode, "vnni") == 0 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512vbmi")
        && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
}

// IQ2_XS and IQ2_S use one four-bit scale per sixteen weights.
// Transform scale nibbles once and replicate four independent multipliers
// over the adjacent pairs of a 64-element chunk.
#define PLASMA_IQ2_ISA __attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq,avx2,f16c,fma,avx512vbmi")))
PLASMA_IQ2_ISA static inline __m512i plasma_scaled_dot(__m512i sum, __m512i grid, uint64_t signs,
        const int8_t *q, const uint8_t *scales) {
    uint16_t raw;
    memcpy(&raw, scales, sizeof(raw));
    const __m512i nib = _mm512_setr_epi64(0, 0, 0x0004000400040004, 0x0004000400040004,
            0x0008000800080008, 0x0008000800080008, 0x000c000c000c000c, 0x000c000c000c000c);
    const __m512i factors = _mm512_srlv_epi16(_mm512_set1_epi16(raw), nib);
    const __m512i scale = _mm512_add_epi16(_mm512_set1_epi16(1),
            _mm512_slli_epi16(_mm512_and_si512(factors, _mm512_set1_epi16(15)), 1));
    const __m512i act = _mm512_loadu_si512(q);
    const __m512i signed_q = _mm512_mask_sub_epi8(act, signs, _mm512_setzero_si512(), act);
    return _mm512_dpwssd_epi32(sum, _mm512_maddubs_epi16(grid, signed_q), scale);
}

PLASMA_IQ2_ISA static inline __m512i plasma_grid(const uint64_t *table, const uint16_t *id) {
    return _mm512_set_epi64(table[id[7]], table[id[6]], table[id[5]], table[id[4]],
                            table[id[3]], table[id[2]], table[id[1]], table[id[0]]);
}

PLASMA_IQ2_ISA static float plasma_dot_xs(const block_iq2_xs *x, const block_q8_K *y, int nb) {
    const __m512i low = _mm512_loadu_si512(ksigns_iq2xs);
    const __m512i high = _mm512_loadu_si512(ksigns_iq2xs + 64);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m512i packed = _mm512_loadu_si512(x[b].qs);
        const __m512i lookup = _mm512_permutex2var_epi8(low, _mm512_srli_epi16(packed, 9), high);
        uint64_t masks[4];
        uint16_t ids[32];
        _mm256_storeu_si256((__m256i *) masks, _mm512_cvtepi16_epi8(lookup));
        _mm512_storeu_si512(ids, _mm512_and_si512(packed, _mm512_set1_epi16(511)));
        __m512i sum = _mm512_setzero_si512();
        for (int t = 0; t < 4; ++t) {
            sum = plasma_scaled_dot(sum, plasma_grid(iq2xs_grid, ids + 8*t), masks[t],
                                    y[b].qs + 64*t, x[b].scales + 2*t);
        }
        const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b].d) * y[b].d), _mm256_cvtepi32_ps(lanes), acc);
    }
    return 0.125f * hsum_float_8(acc);
}

PLASMA_IQ2_ISA static float plasma_dot_s(const block_iq2_s *x, const block_q8_K *y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; ++b) {
        const __m512i low = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i *) x[b].qs));
        const __m128i high = _mm_loadl_epi64((const __m128i *) x[b].qh);
        const __m512i copies = _mm512_multishift_epi64_epi8(_mm512_set1_epi64(0x0e0c0a0806040200LL),
                    _mm512_cvtepu16_epi64(high));
        const __m512i packed = _mm512_and_si512(copies, _mm512_set1_epi8(3));
        const __m512i bits = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(packed));
        uint16_t ids[32];
        _mm512_storeu_si512(ids, _mm512_or_si512(low, _mm512_slli_epi16(bits, 8)));
        __m512i sum = _mm512_setzero_si512();
        for (int t = 0; t < 4; ++t) {
            uint64_t signs;
            memcpy(&signs, x[b].qs + 32 + 8*t, sizeof(signs));
            sum = plasma_scaled_dot(sum, plasma_grid(iq2s_grid, ids + 8*t), signs,
                                    y[b].qs + 64*t, x[b].scales + 2*t);
        }
        const __m256i lanes = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64(sum, 1));
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(x[b].d) * y[b].d), _mm256_cvtepi32_ps(lanes), acc);
    }
    return 0.125f * hsum_float_8(acc);
}
#undef PLASMA_IQ2_ISA
