// Q4_K and Q5_K both start with a 16-byte block header. One aligned load
// supplies the two FP16 multipliers and the six pairs of scale bytes.
layout(constant_id = 3) const uint PLASMA_XE_HEADER = 0;
layout(binding = 0) readonly buffer XeHeaders { uvec4 xe_words[]; };

uvec4 xe_load_header(uint block_index, uint half_index) {
#ifdef DATA_A_Q4_K
    const uint vectors_per_block = 9;
#else
    const uint vectors_per_block = 11;
#endif
    const uvec4 header = xe_words[block_index * vectors_per_block];
    return uvec4(header.x, (header.yzw >> (16u * half_index)) & uvec3(65535u));
}
