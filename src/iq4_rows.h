/* Included in the private ggml quantization translation unit. */
#include <immintrin.h>

__attribute__((target("avx2,f16c")))
static void plasma_iq4_avx2(const block_iq4_nl *x, float *out, int64_t n) {
    const __m128i table = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i mask = _mm_set1_epi8(15);
    for (int64_t i = 0; i < n / 32; ++i, out += 32) {
        const __m256 scale = _mm256_set1_ps(_cvtsh_ss(x[i].d));
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
        const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
        _mm256_storeu_ps(out, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo))));
        _mm256_storeu_ps(out+8, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)))));
        _mm256_storeu_ps(out+16, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi))));
        _mm256_storeu_ps(out+24, _mm256_mul_ps(scale, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)))));
    }
}

__attribute__((target("avx512f,avx512bw,f16c")))
static void plasma_iq4_avx512(const block_iq4_nl *x, float *out, int64_t n) {
    const __m128i table = _mm_loadu_si128((const __m128i *) kvalues_iq4nl);
    const __m128i mask = _mm_set1_epi8(15);
    for (int64_t i = 0; i < n / 32; ++i, out += 32) {
        const __m512 scale = _mm512_set1_ps(_cvtsh_ss(x[i].d));
        const __m128i bytes = _mm_loadu_si128((const __m128i *) x[i].qs);
        const __m128i lo = _mm_shuffle_epi8(table, _mm_and_si128(bytes, mask));
        const __m128i hi = _mm_shuffle_epi8(table, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask));
        _mm512_storeu_ps(out, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo))));
        _mm512_storeu_ps(out+16, _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi))));
    }
}

static int plasma_row_isa;
__attribute__((constructor))
static void plasma_choose_rows(void) {
    const char *mode = getenv("PLASMA_ROWS");
    __builtin_cpu_init();
    if (!mode || !__builtin_cpu_supports("f16c")) return;
    if (strcmp(mode, "avx512") == 0 && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512f")) plasma_row_isa = 512;
    else if (strcmp(mode, "avx2") == 0 && __builtin_cpu_supports("avx2")) plasma_row_isa = 256;
}

