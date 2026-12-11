#pragma once

// CPU graph diagnostics. Worker zero samples each node across the existing
// barrier. Read router IDs before the allocator can reuse their storage.
enum plasma_kind { PL_OTHER, PL_HEAD, PL_DENSE, PL_EXPERT, PL_ROUTER, PL_EMBED, PL_COUNT };
struct plasma_measure {
    int64_t us;
    uint64_t bytes;
    uint64_t unshared;
    int calls;
};

static bool plasma_trace;
static int64_t plasma_draft_vocab;
static int64_t plasma_head_rows(const struct ggml_tensor *node) {
    if (plasma_draft_vocab && node->ne[1] == 1 && !strcmp(node->name, "plasma_mtp_proposal"))
        return MIN(plasma_draft_vocab, node->ne[0]);
    return node->ne[0];
}
__attribute__((constructor))
static void plasma_init_trace(void) {
    const char *limit = getenv("PLASMA_DRAFT_VOCAB");
    if (limit && (!strcmp(limit, "32768") || !strcmp(limit, "65536") || !strcmp(limit, "131072")))
        plasma_draft_vocab = atoi(limit);
    const char *value = getenv("PLASMA_TRACE");
    plasma_trace = value && !strcmp(value, "1");
}

static int plasma_measure_node(struct plasma_measure *stats, const struct ggml_tensor *node) {
    const struct ggml_tensor *w = node->src[0];
    int kind = PL_OTHER;
    uint64_t bytes = 0;
    uint64_t unshared = 0;
    if (ggml_is_empty(node)) return PL_OTHER;
    if (w && node->op == GGML_OP_MUL_MAT_ID && w->ne[2] <= 256) {
        const struct ggml_tensor *ids = node->src[2];
        uint64_t seen[4] = {0};
        kind = PL_EXPERT;
        const size_t matrix = ggml_row_size(w->type, w->ne[0]) * w->ne[1];
        for (int64_t t = 0; t < ids->ne[1]; ++t) {
            for (int64_t s = 0; s < ids->ne[0]; ++s) {
                int32_t id;
                memcpy(&id, (char *) ids->data + t*ids->nb[1] + s*ids->nb[0], sizeof(id));
                if (id < 0 || id >= w->ne[2]) continue;
                const uint64_t bit = UINT64_C(1) << (id % 64);
                if (!(seen[id / 64] & bit)) bytes += matrix;
                seen[id / 64] |= bit;
                unshared += matrix;
            }
        }
    } else if (w && node->op == GGML_OP_MUL_MAT && strstr(w->name, ".weight")) {
        kind = !strcmp(w->name, "output.weight") ? PL_HEAD :
            strstr(w->name, "ffn_gate_inp.weight") ? PL_ROUTER : PL_DENSE;
        bytes = ggml_nbytes(w);
        if (kind == PL_HEAD)
            bytes = ggml_row_size(w->type, w->ne[0]) * plasma_head_rows(node);
        unshared = bytes * node->ne[1];
    } else if (w && node->op == GGML_OP_GET_ROWS && strstr(w->name, ".weight")) {
        kind = PL_EMBED;
        bytes = ggml_row_size(w->type, w->ne[0]) * ggml_nelements(node->src[1]);
        unshared = bytes;
    }
    stats[kind].bytes += bytes;
    stats[kind].unshared += unshared;
    stats[kind].calls++;
    return kind;
}

static void plasma_emit_trace(const struct plasma_measure *stats, int width) {
    static const char *names[] = {"other", "head", "dense", "expert", "router", "embedding"};
    for (int i = 0; i < PL_COUNT; ++i) {
        if (!stats[i].calls) continue;
        fprintf(stderr, "PLASMA_TRACE %d %s %d %" PRId64 " %" PRIu64 " %" PRIu64 "\n",
            width, names[i], stats[i].calls, stats[i].us, stats[i].bytes, stats[i].unshared);
    }
}
