#include "ggml.h"
#include "ggml-cpu.h"
#include <iostream>
#include <random>
#include <vector>
#include <cstring>
#include <chrono>
#include <cmath>
#include <cstdlib>

// Use an odd number of output rows so the cutoff can bisect a worker tile.
static bool proposal_only() {
    constexpr int rows = 32831;
    auto *ctx = ggml_init({40u << 20, nullptr, false});
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, 256, rows);
    ggml_set_name(w, "output.weight");
    std::memset(w->data, 0, ggml_nbytes(w));
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_set_f32(x, 1.0f);
    auto *target = ggml_mul_mat(ctx, w, x);
    auto *proposal = ggml_mul_mat(ctx, w, x);
    ggml_set_name(proposal, "plasma_mtp_proposal");
    auto *graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, target);
    ggml_build_forward_expand(graph, proposal);
    if (ggml_graph_compute_with_ctx(ctx, graph, 3) != GGML_STATUS_SUCCESS) return false;
    const bool limited = std::getenv("PLASMA_DRAFT_VOCAB") != nullptr;
    bool ok = true;
    for (int i = 0; i < rows; ++i) {
        float expected = limited && i >= 32768 ? -INFINITY : 0.0f;
        ok &= ggml_get_f32_1d(proposal, i) == expected && ggml_get_f32_1d(target, i) == 0.0f;
    }
    ggml_free(ctx);
    return ok;
}

int main(int argc, char **) {
    const bool timing = argc > 1;
    if (!timing && !proposal_only()) return 2;
    std::mt19937 rng(41);
    for (auto type : {GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        for (int width : {512, 2048, 8192}) {
            if (timing && width != 2048) continue;
            const int rows = timing ? 8192 : 259;
            auto *ctx = ggml_init({(timing ? 256u : 64u) << 20, nullptr, false});
            auto *w = ggml_new_tensor_2d(ctx, type, width, rows);
            std::vector<float> weights(width * rows);
            for (auto &v : weights) v = (int(rng()%65535)-32767)*0.000013f;
            ggml_quantize_chunk(type, weights.data(), w->data, 0, rows, width, nullptr);
            for (int cols = 1; cols <= 7; ++cols) {
                auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, cols);
                auto *in = static_cast<float *>(x->data);
                for (int i = 0; i < width*cols; ++i) in[i] = (int(rng()%16384)-8192)*0.000601f;
                auto *y = ggml_mul_mat(ctx, w, x);
                auto *graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, y);
                const int rounds = timing ? 40 : 1;
                auto start = std::chrono::steady_clock::now();
                for (int i = 0; i < rounds; ++i) {
                    if (ggml_graph_compute_with_ctx(ctx, graph, timing ? 1 : 3) != GGML_STATUS_SUCCESS) return 1;
                }
                const auto elapsed = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now()-start);
                uint64_t hash = 14695981039346656037ULL;
                for (int i = 0; i < rows*cols; ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, static_cast<float *>(y->data)+i, 4);
                    hash = (hash ^ bits) * 1099511628211ULL;
                }
                std::cout << ggml_type_name(type) << " " << width << " " << cols << " " << hash;
                if (timing) std::cout << " " << elapsed.count() / (rows * rounds);
                std::cout << "\n";
            }
            ggml_free(ctx);
        }
    }
}
