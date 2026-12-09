#pragma once
#include <atomic>
#include <cstdint>
#include <cstdlib>

// One lease per VkDeviceMemory backing allocation. Imported host pages are
// already covered by the CPU memory boundary. Subbuffers share their lease.
class plasma_vulkan_lease {
    inline static std::atomic<uint64_t> live{0};
    uint64_t bytes = 0;
public:
    plasma_vulkan_lease() = default;
    plasma_vulkan_lease(const plasma_vulkan_lease &) = delete;
    plasma_vulkan_lease &operator=(const plasma_vulkan_lease &) = delete;

    bool acquire(uint64_t size) {
        static const uint64_t cap = [] {
            const char *s = std::getenv("PLASMA_GPU_BUDGET");
            return s ? static_cast<uint64_t>(std::strtoull(s,nullptr,10)) : UINT64_MAX;
        }();
        uint64_t old = live.load(std::memory_order_relaxed);
        do {
            if (size > cap || old > cap-size || bytes) return false;
        } while (!live.compare_exchange_weak(old,old+size,std::memory_order_relaxed));
        bytes=size;
        return true;
    }
    ~plasma_vulkan_lease() { live.fetch_sub(bytes,std::memory_order_relaxed); }
};

