#include <chrono>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <thread>
#include <vector>

int main(int argc, char **argv) {
    const unsigned workers = argc > 1 ? std::stoul(argv[1]) : 1;
    if (workers < 1 || workers > 256) return 2;
    const size_t words = 32u << 20;
    const unsigned passes = 8;
    std::vector<uint64_t> data(words);
    std::iota(data.begin(), data.end(), uint64_t(1));
    std::vector<uint64_t> sums(workers);
    std::vector<std::thread> threads;
    const auto start = std::chrono::steady_clock::now();
    for (unsigned i=0; i<workers; ++i) {
        threads.emplace_back([&,i] {
            uint64_t s=0;
            for (unsigned pass=0; pass<passes; ++pass) {
                asm volatile("" ::: "memory");
                s=std::accumulate(data.begin()+words*i/workers, data.begin()+words*(i+1)/workers,s);
            }
            sums[i]=s;
        });
    }
    for (auto &t : threads) t.join();
    double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (std::accumulate(sums.begin(),sums.end(),uint64_t(0)) != passes*(uint64_t(words)*(words+1)/2)) return 1;
    std::cout << "{\"threads\":" << workers << ",\"buffer_bytes\":" << words*8
              << ",\"stream_read_GB_s\":" << words*8*passes/sec/1e9 << "}\n";
}
