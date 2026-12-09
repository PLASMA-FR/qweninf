/* Two 32-weight subblocks per iteration, with a single 64-byte VNNI dot.
 * The final eight float lanes retain ggml's block accumulation order. */
#include <immintrin.h>

__attribute__((target("avx512f,avx512bw,avx512vnni,avx512dq,avx2,f16c,fma")))
static float plasma_dot_vnni(const block_iq2_xxs *x, const block_q8_K *y, int nb) {
    __m256 acc = _mm256_setzero_ps();
    const __m256i shifts = _mm256_setr_epi32(0,7,14,21,0,7,14,21);
    const __m512i zero = _mm512_setzero_si512();
    const __m128i packed_indices = _mm_setr_epi8(0,1,2,3,8,9,10,11,-1,-1,-1,-1,-1,-1,-1,-1);
    for (int b = 0; b < nb; ++b) {
        __m512i sum = zero;
        for (int pair = 0; pair < 4; ++pair) {
            const __m128i codes = _mm_loadu_si128((const __m128i *)(x[b].qs + 8*pair));
            const __m256i grid_ids = _mm256_cvtepu8_epi32(_mm_shuffle_epi8(codes, packed_indices));
            const __m512i grid = _mm512_i32gather_epi64(grid_ids, iq2xxs_grid, 8);
            const int a = _mm_extract_epi32(codes, 1);
            const int c = _mm_extract_epi32(codes, 3);
            const __m256i signs = _mm256_set_m128i(_mm_set1_epi32(c), _mm_set1_epi32(a));
            const __m256i ids = _mm256_and_si256(_mm256_srlv_epi32(signs, shifts), _mm256_set1_epi32(127));
            const __m512i sign_bytes = _mm512_i32gather_epi64(ids, keven_signs_q2xs, 8);
            const __m512i q = _mm512_loadu_si512(y[b].qs + pair*64);
            const __m512i signed_q = _mm512_mask_sub_epi8(q, _mm512_movepi8_mask(sign_bytes), zero, q);
            const __m512i dot = _mm512_dpbusd_epi32(zero, grid, signed_q);
            const int scale_a = 1 + 2*((unsigned)a >> 28);
            const int scale_c = 1 + 2*((unsigned)c >> 28);
            const __m512i scale = _mm512_mask_blend_epi32(0xff00, _mm512_set1_epi32(scale_a), _mm512_set1_epi32(scale_c));
            sum = _mm512_add_epi32(sum, _mm512_mullo_epi32(scale, dot));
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
    plasma_vnni = mode && strcmp(mode, "vnni") == 0 && __builtin_cpu_supports("avx512vnni")
        && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("f16c") && __builtin_cpu_supports("fma");
}

