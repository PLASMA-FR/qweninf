#include "ggml.h"
#include "ggml-cpu.h"
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

int main() {
    uint64_t hash = 14695981039346656037ULL;
    for (int nt : {1,2,3,6,7}) for (int act_rows : {1,4}) for (int threads : {1,3,4}) {
        auto *ctx=ggml_init({8u << 20,nullptr,false});
        constexpr int width=256, rows=37, experts=6, selected=4;
        auto *w=ggml_new_tensor_3d(ctx,GGML_TYPE_Q4_0,width,rows,experts);
        auto *x=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,act_rows,nt);
        auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,selected,nt);
        std::mt19937 rng(73);
        std::vector<float> weights(width*rows*experts);
        for (float &v : weights) v=(int(rng()%255)-127)*.0078125f;
        ggml_quantize_chunk(GGML_TYPE_Q4_0,weights.data(),w->data,0,rows*experts,width,nullptr);
        auto *in=static_cast<float *>(x->data);
        for (int i=0; i<ggml_nelements(x); ++i) in[i]=(int(rng()%255)-127)*.03125f;
        int32_t indices[]={5,1,5,-1};
        for (int i=0; i<nt; ++i) {
            indices[1] = (i + 1) % experts;
            memcpy(static_cast<int32_t *>(ids->data)+i*selected,indices,sizeof(indices));
        }
        auto *y=ggml_mul_mat_id(ctx,w,x,ids);
        auto *graph=ggml_new_graph(ctx);
        ggml_build_forward_expand(graph,y);
        if (ggml_graph_compute_with_ctx(ctx,graph,threads)!=GGML_STATUS_SUCCESS) return 1;
        for (int i=0;i<ggml_nelements(y);++i) {
            uint32_t bits;
            memcpy(&bits,static_cast<float *>(y->data)+i,4);
            hash=(hash^bits)*1099511628211ULL;
        }
        ggml_free(ctx);
    }
    std::cout << hash << "\n";
}
