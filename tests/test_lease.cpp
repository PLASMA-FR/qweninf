#include "vulkan_budget.h"
#include "draft_window.h"
#include "recent_pages.h"
int main() {
    setenv("PLASMA_GPU_BUDGET","1024",1);
    plasma_vulkan_lease a;
    if (!a.acquire(768)) return 1;
    { plasma_vulkan_lease b; if (b.acquire(257) || !b.acquire(256)) return 2; }
    plasma_vulkan_lease c;
    if (!c.acquire(256)) return 3;
    setenv("PLASMA_ADAPT_DRAFT","1",1);
    plasma_draft_window w;
    for (int i=1;i<=80;++i) {
        int cap=i%7+1;
        int k=w.begin(cap,1000*i);
        if (k<1 || k>cap || k>5) return 4;
        w.proposed=k;
        w.finish(k+1,k,1000*i+100+k*10);
    }
    if (w.steps != 80) return 5;
    setenv("PLASMA_PREFETCH_DEPTH", "16", 1);
    setenv("PLASMA_PREFETCH", "recent", 1);
    if (plasma_hint_limit() != 16) return 6;
    if (plasma_skip_row_hint(4096, 4096, 4096)) return 7;
    if (!plasma_skip_row_hint(4096, 4096, 4096)) return 8;
    if (plasma_skip_row_hint(8192, 8192, 4096)) return 9;
    return 0;
}

