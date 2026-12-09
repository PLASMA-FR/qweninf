#pragma once
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>

// Per request. Samples include drafting, target verification and any replay.
struct plasma_draft_window {
    std::array<double,6> rate{};
    std::array<unsigned,6> observations{};
    unsigned steps = 0;
    int active = 1;
    int64_t started = 0;
    int proposed = 0;
    double acceptance = 1.0;

    static bool enabled() {
        static const bool on = [] {
            const char *value = std::getenv("PLASMA_ADAPT_DRAFT");
            return value && std::strcmp(value,"1") == 0;
        }();
        return on;
    }

    int begin(int room, int64_t now) {
        if (!enabled() || room <= 0) return room;
        const int ceiling = std::min(5, room);
        int best = 1;
        for (int k=1; k<=ceiling; ++k) {
            if (observations[k] < 3) { best=k; break; }
            if (rate[k] > rate[best]) best=k;
        }
        if (steps > 0 && steps % 24 == 0) {
            best = acceptance < .45 ? std::max(1,best-1) : std::min(ceiling,best+1);
        }
        active=best;
        started=now;
        proposed=0;
        return active;
    }

    void finish(int delivered, int accepted, int64_t now) {
        if (!started || !proposed || now <= started) return;
        const double speed = 1.e6*delivered/(now-started);
        rate[active] = observations[active] ? 0.75*rate[active]+0.25*speed : speed;
        acceptance = .75*acceptance+.25*accepted/proposed;
        ++observations[active];
        ++steps;
        started=0;
    }
};

