#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int rows = 1024;
constexpr int blocks = 8;

static uint64_t hash_values(const float *v, size_t n) {
    uint64_t hash = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits;
        std::memcpy(&bits, v + i, sizeof(bits));
        hash = (hash ^ bits) * 1099511628211ULL;
    }
    return hash;
}

template<class F> static double measure(F run) {
    std::array<double,9> samples;
    run();
    for (double &s : samples) {
        auto start = Clock::now();
        for (int r = 0; r < 32; ++r) run();
        s = std::chrono::duration<double,std::nano>(Clock::now()-start).count() / (32*rows);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size()/2];
}

template<class Block>
static void measure_experts(const char *name, ggml_type type, const std::vector<block_q8_K> &act) {
    std::mt19937 rng(943);
    std::vector<Block> w(rows*blocks);
    std::vector<float> output(rows);
    for (auto &b : w) {
        for (size_t i = 0; i < sizeof(b); ++i) reinterpret_cast<unsigned char *>(&b)[i] = rng();
        b.d = ggml_fp32_to_fp16(float(1 + rng()%8192) / 32768.f);
    }
    auto dot = ggml_get_type_traits_cpu(type)->vec_dot;
    double ns = measure([&] {
        for (int i = 0; i < rows; ++i) dot(256*blocks, &output[i], 0, &w[i*blocks], 0, act.data(), 0, 1);
    });
    std::cout << ",\"" << name << "_ns_per_2048\":" << ns << ",\"" << name
              << "_hash\":\"" << hash_values(output.data(), output.size()) << "\"";
}

int main() {
    ggml_cpu_init();
    std::mt19937 rng(20261209);
    std::vector<block_iq2_xxs> w(rows*blocks);
    std::vector<block_q8_K> act(blocks);
    std::vector<block_iq4_nl> table(rows*4);
    for (auto &b : w) {
        b.d = ggml_fp32_to_fp16(float(1 + rng()%8192) / 32768.f);
        for (auto &q : b.qs) q = uint16_t(rng());
    }
    for (auto &b : act) {
        b.d = float(1 + rng()%8192) / 32768.f;
        for (auto &q : b.qs) q = int(rng()%256)-128;
    }
    for (auto &b : table) {
        b.d = uint16_t(rng() % 0x7c00) | (rng()%2 ? 0x8000 : 0);
        for (auto &q : b.qs) q = uint8_t(rng());
    }
    auto dot = ggml_get_type_traits_cpu(GGML_TYPE_IQ2_XXS)->vec_dot;
    auto decode = ggml_get_type_traits(GGML_TYPE_IQ4_NL)->to_float;
    std::vector<float> logits(rows), values(rows*128);
    double dot_ns = measure([&] {
        for (int i = 0; i < rows; ++i) dot(256*blocks, &logits[i], 0, &w[i*blocks], 0, act.data(), 0, 1);
    });
    double rows_ns = measure([&] {
        for (int i = 0; i < rows; ++i) decode(&table[4*i], &values[i*128], 128);
    });
    std::cout << "{\"dot_ns_per_2048\":" << dot_ns << ",\"row_ns_per_128\":" << rows_ns
              << ",\"dot_hash\":\"" << hash_values(logits.data(), logits.size())
              << "\",\"row_hash\":\"" << hash_values(values.data(), values.size()) << "\"";
    measure_experts<block_iq2_xs>("xs", GGML_TYPE_IQ2_XS, act);
    measure_experts<block_iq2_s>("s", GGML_TYPE_IQ2_S, act);
    std::cout << "}\n";
}
