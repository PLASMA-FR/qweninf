/* The caller has quantized the activation rows in the shared workspace. */
static bool plasma_direct_experts;

__attribute__((constructor))
static void plasma_choose_experts(void) {
    const char *value = getenv("PLASMA_EXPERTS");
    plasma_direct_experts = value && strcmp(value, "direct") == 0;
}

static void plasma_expert_decode(const struct ggml_compute_params *params, struct ggml_tensor *dst) {
    const struct ggml_tensor *weights = dst->src[0];
    const struct ggml_tensor *input = dst->src[1];
    const struct ggml_tensor *ids = dst->src[2];
    const enum ggml_type act_type = type_traits_cpu[weights->type].vec_dot_type;
    const ggml_vec_dot_t dot = type_traits_cpu[weights->type].vec_dot;
    const bool converted = input->type != act_type;
    const size_t stride = converted ? ggml_row_size(act_type, input->ne[0]) : input->nb[1];
    const char *activations = converted ? params->wdata : input->data;
    if (converted) {
        ggml_barrier(params->threadpool);
    }

    // Partition disjoint cache-line tiles across the selected expert slots.
    // Repeated expert IDs still produce separate, correctly ordered output rows.
    const int64_t rows = weights->ne[1];
    const int64_t tiles_per_slot = (rows + 15) / 16;
    const int64_t tiles = ids->ne[0] * tiles_per_slot;
    const int64_t begin = tiles * params->ith / params->nth;
    const int64_t end = tiles * (params->ith + 1) / params->nth;
    for (int64_t tile = begin; tile < end;) {
        const int64_t slot = tile / tiles_per_slot;
        const int64_t next = MIN(end, (slot + 1)*tiles_per_slot);
        const int64_t first = (tile - slot*tiles_per_slot)*16;
        const int64_t last = MIN(rows, (next - slot*tiles_per_slot)*16);
        const int32_t id = *(const int32_t *)((const char *)ids->data + slot*ids->nb[0]);
        float *out = (float *)((char *)dst->data + slot*dst->nb[1]);
        GGML_ASSERT(id >= -1 && id < weights->ne[2]);
        if (id == -1) {
            memset(out + first, 0, (last-first)*sizeof(float));
        } else {
            const char *matrix = (const char *)weights->data + id*weights->nb[2];
            const char *act = activations + (slot % input->ne[1])*stride;
            for (int64_t row = first; row < last; ++row) {
                dot(weights->ne[0], out + row, 0, matrix + row*weights->nb[1], 0, act, 0, 1);
            }
        }
        tile = next;
    }
    ggml_compute_forward_mul_mat_id_scale(params,dst);
}

