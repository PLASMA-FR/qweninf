#pragma once
#include <cstdint>
#include <cstdlib>
#include <cstring>

// A collision or expired entry causes an ordinary prefetch. A false hot hint
// can only defer I/O until the mandatory embedding load.
static bool plasma_skip_row_hint(uintptr_t address, size_t size, size_t page) {
    static const char *mode = std::getenv("PLASMA_PREFETCH");
    if (!mode) return false;
    if (std::strcmp(mode,"off") == 0) return true;
    if (std::strcmp(mode,"recent") != 0 || size != page) return false;
    struct stamp { uintptr_t page_id; uint64_t tick; };
    static thread_local stamp slots[1024]{};
    static thread_local uint64_t tick;
    ++tick;
    const auto page_id = address/page;
    auto &slot = slots[(page_id ^ (page_id >> 11)) & 1023];
    if (slot.tick && slot.page_id == page_id && tick-slot.tick <= 256) return true;
    slot = {page_id,tick};
    return false;
}


// Limit distinct merged read hints per call. All requested rows are still read.
static size_t plasma_hint_limit() {
    static const size_t limit = [] {
        const char *value = std::getenv("PLASMA_PREFETCH_DEPTH");
        if (!value || !*value) return SIZE_MAX;
        char *end = nullptr;
        const unsigned long depth = std::strtoul(value, &end, 10);
        return !*end && depth > 0 ? static_cast<size_t>(depth) : SIZE_MAX;
    }();
    return limit;
}
