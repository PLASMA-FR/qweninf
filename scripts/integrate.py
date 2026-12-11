"""Apply PLASMA only to a private checkout of the locked backend."""

import filecmp
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
root = Path(__file__).resolve().parents[1]


def copy_changed(source, destination):
    if not destination.exists() or not filecmp.cmp(source, destination, shallow=False):
        shutil.copyfile(source, destination)


def inject(path, header, declaration, body, guard):
    file = src / path
    content = file.read_text()
    copy_changed(root / "src" / header, file.with_name(header))
    if f'#include "{header}"' in content:
        return
    if content.count(declaration) != 1:
        raise RuntimeError(f"unexpected backend revision in {file}")
    start = content.index(declaration)
    brace = content.index("{", start) + 1
    content = (
        content[:start]
        + f'#if {guard}\n#include "{header}"\n#endif\n'
        + content[start:brace]
        + f"\n#if {guard}\n{body}\n#endif\n"
        + content[brace:]
    )
    file.write_text(content)


inject(
    "ggml/src/ggml-quants.c",
    "iq4_rows.h",
    "void dequantize_row_iq4_nl(",
    "    if (plasma_row_isa == 512) { plasma_iq4_avx512(x,y,k); return; }\n"
    "    if (plasma_row_isa == 256) { plasma_iq4_avx2(x,y,k); return; }",
    "defined(__x86_64__)",
)
inject(
    "ggml/src/ggml-cpu/arch/x86/quants.c",
    "iq2_dot.h",
    "void ggml_vec_dot_iq2_xxs_q8_K(",
    "    if (plasma_vnni && nrc == 1) { *s = plasma_dot_vnni(vx,vy,n/QK_K); return; }",
    "defined(__AVX2__) && defined(__x86_64__)",
)


cpu = src / "ggml/src/ggml-cpu/ggml-cpu.c"
copy_changed(root / "src/expert_decode.h", cpu.with_name("expert_decode.h"))
text = cpu.read_text()
if '#include "expert_decode.h"' not in text:
    signature = "static void ggml_compute_forward_mul_mat_id(\n"
    dispatch = "    if (ith == 0) {\n        // initialize matrix_row_counts"
    if text.count(signature) != 1 or text.count(dispatch) != 1:
        raise RuntimeError("expert matmul integration point changed")
    text = text.replace(signature, '#include "expert_decode.h"\n\n' + signature)
    text = text.replace(
        dispatch,
        """    if (plasma_direct_experts && ids->ne[1] == 1 && ne12 == 1 && ne13 == 1 && ggml_is_quantized(type)) {
        plasma_expert_decode(params, dst);
        return;
    }

"""
        + dispatch,
    )
    cpu.write_text(text)

server = src / "tools/server/server-context.cpp"
copy_changed(root / "src/draft_window.h", server.with_name("draft_window.h"))
text = server.read_text()
if '#include "draft_window.h"' not in text:
    edits = {
        "struct server_slot {": '#include "draft_window.h"\n\nstruct server_slot {\n    plasma_draft_window plasma_window;',
        "            spec_draft.clear();": "            plasma_window = {};\n            spec_draft.clear();",
        "/* .n_max    = */ n_draft_max,": "/* .n_max    = */ slot.plasma_window.begin(n_draft_max, ggml_time_us()),",
        "            slot.stats.n_draft_tokens += draft.size();": "            slot.plasma_window.proposed = (int) draft.size();\n            slot.stats.n_draft_tokens += draft.size();",
        "            slot.stats.n_draft_accepted += n_accepted;": "            slot.plasma_window.finish((int)ids.size(), (int)n_accepted, ggml_time_us());\n            slot.stats.n_draft_accepted += n_accepted;",
    }
    for key, val in edits.items():
        if text.count(key) != 1:
            raise RuntimeError(f"speculative integration mismatch: {key}")
        text = text.replace(key, val)
    server.write_text(text)
spec = src / "common/speculative.cpp"
text = spec.read_text()
start = text.index("struct common_speculative_impl_draft_mtp :")
end = text.index("struct common_speculative_impl_", start + 10)
part = text[start:end]
old = "if (params.n_max <= (int) result.size())"
new = "if (params.n_max <= (int) result.size() || (dp.n_max > 0 && dp.n_max <= (int) result.size()))"
if old in part:
    if part.count(old) != 1:
        raise RuntimeError("MTP draft loop changed")
    spec.write_text(text[:start] + part.replace(old, new) + text[end:])

vk = src / "ggml/src/ggml-vulkan"
copy_changed(root / "src/vulkan_budget.h", vk / "vulkan_budget.h")
types = vk / "ggml-vulkan-types.h"
text = types.read_text()
if "plasma_vulkan_lease lease;" not in text:
    if text.count("struct vk_buffer_struct {") != 1:
        raise RuntimeError("unexpected Vulkan buffer definition")
    types.write_text(
        '#include "vulkan_budget.h"\n'
        + text.replace(
            "struct vk_buffer_struct {",
            "struct vk_buffer_struct {\n    plasma_vulkan_lease lease;",
        )
    )
alloc = vk / "ggml-vulkan-buffers.cpp"
text = alloc.read_text()
where = "    vk::MemoryRequirements mem_req = device->device.getBufferMemoryRequirements(buf->buffer);"
if "buf->lease.acquire" not in text:
    if text.count(where) != 1:
        raise RuntimeError("upstream insertion point changed")
    alloc.write_text(
        text.replace(
            where,
            where
            + """
    if (!import_ptr && !buf->lease.acquire(mem_req.size)) {
        device->device.destroyBuffer(buf->buffer);
        throw vk::OutOfDeviceMemoryError("PLASMA shared GPU buffer budget exceeded");
    }
""",
        )
    )
mm = src / "src/llama-mmap.cpp"
copy_changed(root / "src/recent_pages.h", mm.with_name("recent_pages.h"))
text = mm.read_text()
where = "        if (madvise(const_cast<void *>(range.addr), range.size, MADV_WILLNEED) != 0)"
if "plasma_skip_row_hint" not in text:
    if text.count(where) != 1:
        raise RuntimeError("upstream insertion point changed")
    mm.write_text(
        '#include "recent_pages.h"\n'
        + text.replace(
            where,
            "        if (plasma_skip_row_hint((uintptr_t)range.addr, range.size, page)) continue;\n"
            + where,
        )
    )

text = mm.read_text()
if "plasma_hint_limit()" not in text:
    marker = (
        "#else\n    for (const auto & range : mr) {\n        // TODO: in a follow-up"
    )
    if text.count(marker) != 1 or text.count(where) != 1:
        raise RuntimeError("upstream prefetch depth insertion point changed")
    mm.write_text(
        text.replace(
            marker,
            marker.replace(
                "    for", "    size_t remaining = plasma_hint_limit();\n    for"
            ),
        ).replace(
            where, "        if (!remaining) break;\n        --remaining;\n" + where
        )
    )


def rewrite_once(path, marker, substitutions):
    content = path.read_text()
    if marker in content:
        return
    for source, replacement in substitutions:
        if content.count(source) != 1:
            raise RuntimeError(f"unexpected integration point {source!r} in {path}")
        content = content.replace(source, replacement)
    path.write_text(content)


copy_changed(root / "src/decode_trace.h", cpu.with_name("decode_trace.h"))
graph = "static thread_ret_t ggml_graph_compute_thread(void * data) {"
before = "        // TODO: move fused-op detection into ggml_graph_plan"
barrier = """        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }"""
rewrite_once(
    cpu,
    "plasma_emit_trace(stats, width)",
    [
        (
            graph,
            graph
            + """
    const bool tracing = plasma_trace && ((struct ggml_compute_state *) data)->ith == 0;
    struct plasma_measure stats[PL_COUNT] = {0};
    int width = 0;""",
        ),
        (
            before,
            """        int category = 0;
        int64_t start_us = 0;
        if (tracing) {
            if (node->op == GGML_OP_MUL_MAT_ID) width = (int) node->src[2]->ne[1];
            category = plasma_measure_node(stats, node);
            start_us = ggml_time_us();
        }
"""
            + before,
        ),
        (
            barrier,
            barrier.removesuffix("    }")
            + """        if (tracing) stats[category].us += ggml_time_us() - start_us;
    }
    if (tracing) plasma_emit_trace(stats, width);""",
        ),
    ],
)

chunk = "static void ggml_compute_forward_mul_mat_one_chunk("
stride = "    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;"
rewrite_once(
    cpu,
    "extern bool plasma_verify(",
    [
        (
            chunk,
            """#include "decode_trace.h"

extern bool plasma_verify(struct ggml_tensor *, const void *, size_t, int64_t, int64_t);

"""
            + chunk,
        ),
        (
            stride,
            stride
            + """

    if (!params->use_ref && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&
        ir1_start == 0 && ir1_end == ne11 && ne11 >= 2 && ne11 <= 6 &&
        (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K) &&
        plasma_verify(dst, wdata, src1_col_stride, ir0_start, ir0_end)) {
        return;
    }""",
        ),
    ],
)

# Select specialization constants only for the Intel integrated Xe-LP device.
# The original full-precision reduction and CPU paths remain available.
shader_dir = vk / "vulkan-shaders"
copy_changed(root / "src/xe_header.glsl", shader_dir / "xe_header.glsl")
for name in ("q4_k", "q5_k"):
    shader = shader_dir / f"mul_mat_vec_{name}.comp"
    begin = "        const FLOAT_TYPEV2 dm = FLOAT_TYPEV2(data_a[ib0 + i].dm);"
    end = "        const uint32_t scale_0_4_l ="
    code = shader.read_text()
    if "PLASMA_XE_HEADER" in code:
        continue
    original = code[code.index(begin) : code.index(end)]
    new = (
        """        FLOAT_TYPEV2 dm;
        uint32_t scale0_u32, scale4_u32, scale8_u32;
        if (PLASMA_XE_HEADER != 0) {
            const uvec4 info = xe_load_header(ib0 + i, v_im);
            dm = FLOAT_TYPEV2(unpackHalf2x16(info.x));
            scale0_u32 = info.y;
            scale4_u32 = info.z;
            scale8_u32 = info.w;
        } else {
"""
        + original.replace("const FLOAT_TYPEV2 ", "").replace("const uint32_t ", "")
        + "        }\n"
    )
    base = '#include "mul_mat_vec_base.glsl"'
    rewrite_once(
        shader,
        "PLASMA_XE_HEADER",
        [(base, base + '\n#include "xe_header.glsl"'), (original, new)],
    )

pipeline = vk / "ggml-vulkan.cpp"
code = pipeline.read_text()
if "plasma_xe_header" not in code:
    lines = [
        s
        for s in code.splitlines()
        if "pipeline_dequant_mul_mat_vec_f" in s
        and "[i]" in s
        and ("[GGML_TYPE_Q4_K]" in s or "[GGML_TYPE_Q5_K]" in s)
        and "{wg_size_subgroup16, rm_kq, i+1}" in s
    ]
    if len(lines) != 4:
        raise RuntimeError("unexpected Vulkan matvec pipeline count")
    init = "    uint32_t rm_iq = 2 * rm_kq;"
    changes = [
        (
            init,
            init
            + """
    const uint32_t plasma_xe_header = device->architecture == INTEL_XE1 &&
        device->properties.deviceType == vk::PhysicalDeviceType::eIntegratedGpu &&
        getenv("PLASMA_XE_HEADER") != nullptr;
    if (getenv("PLASMA_XE_HEADER") && !plasma_xe_header) {
        throw std::runtime_error("Xe kernel requires an Intel integrated Xe1 device");
    }""",
        )
    ]
    for line in lines:
        changes.append(
            (line, line.replace("rm_kq, i+1}", "rm_kq, i+1, plasma_xe_header}"))
        )
    ret = "    return b_type == GGML_TYPE_F32 ? ctx->device->pipeline_dequant_mul_mat_vec_f32_f32[dmmv_wg][a_type][num_cols-1]"
    changes.append(
        (
            ret,
            """    if (ctx->device->architecture == INTEL_XE1 &&
        (a_type == GGML_TYPE_Q4_K || a_type == GGML_TYPE_Q5_K)) {
        static const char *mode = getenv("PLASMA_XE_WG");
        if (mode && strcmp(mode, "subgroup") == 0) dmmv_wg = DMMV_WG_SIZE_SUBGROUP;
        if (mode && strcmp(mode, "large") == 0) dmmv_wg = DMMV_WG_SIZE_LARGE;
    }
"""
            + ret,
        )
    )
    marker = "        device->driver_id = driver_props.driverID;"
    changes.append(
        (
            marker,
            marker
            + """
        if (getenv("PLASMA_INTEL_ONLY")) {
            if (device->vendor_id != VK_VENDOR_ID_INTEL ||
                device->properties.deviceType != vk::PhysicalDeviceType::eIntegratedGpu) {
                throw std::runtime_error("PLASMA requires an Intel integrated Vulkan device");
            }
            fprintf(stderr, "PLASMA_INTEL_VK %04x %s\\n", device->properties.deviceID,
                    device->properties.deviceName.data());
        }""",
        )
    )
    rewrite_once(pipeline, "plasma_xe_header", changes)

# Tag only the standalone MTP projection. The shared weight tensor and every
# target projection are untouched. Its output keeps the full vocabulary shape.
qwen = src / "src/models/qwen4exp.cpp"
mtp_end = """    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz("""
rewrite_once(
    qwen,
    '"plasma_mtp_proposal"',
    [
        (
            mtp_end,
            """    if (cur->op == GGML_OP_MUL_MAT && cur->ne[1] == 1 && loras->empty() &&
        getenv("PLASMA_DRAFT_VOCAB")) {
        ggml_set_name(cur, "plasma_mtp_proposal");
    }
"""
            + mtp_end,
        ),
    ],
)
verify_entry = (
    "    if (!params->use_ref && ne12 == 1 && ne13 == 1 && ne02 == 1 && ne03 == 1 &&"
)
rewrite_once(
    cpu,
    "plasma_head_rows(dst)",
    [
        (
            "    const int64_t ir0_end,\n    const int64_t ir1_start,\n    const int64_t ir1_end) {",
            "    int64_t ir0_end,\n    const int64_t ir1_start,\n    const int64_t ir1_end) {",
        ),
        (
            verify_entry,
            """    if (plasma_draft_vocab && ne11 == 1 && ir0_end > plasma_draft_vocab) {
        const int64_t rows = plasma_head_rows(dst);
        if (ir0_end > rows) {
            float *logits = dst->data;
            for (int64_t i = MAX(rows, ir0_start); i < ir0_end; ++i) logits[i] = -INFINITY;
            if (ir0_start >= rows) return;
            ir0_end = rows;
        }
    }

"""
            + verify_entry,
        ),
    ],
)

mmvq = "    if (device->mmvq_mode == 1) {"
rewrite_once(
    pipeline,
    "plasma_xe_dmmv",
    [
        (
            mmvq,
            """    // The Xe header specialization belongs to the floating activation
    // dequant shader. Keep all other tensor formats on normal dispatch.
    static const bool plasma_xe_dmmv = getenv("PLASMA_XE_HEADER") != nullptr;
    if (plasma_xe_dmmv && device->architecture == INTEL_XE1 &&
        (src0_type == GGML_TYPE_Q4_K || src0_type == GGML_TYPE_Q5_K)) {
        return false;
    }
"""
            + mmvq,
        ),
    ],
)

quants = src / "ggml/src/ggml-cpu/arch/x86/quants.c"
for kind in ("xs", "s"):
    start = f"void ggml_vec_dot_iq2_{kind}_q8_K("
    content = quants.read_text()
    header = content[
        content.index(start) : content.index("{", content.index(start)) + 1
    ]
    marker = f"plasma_dot_{kind}(vx,vy,n/QK_K)"
    rewrite_once(
        quants,
        marker,
        [
            (
                header,
                header
                + f"""
#if defined(__AVX2__) && defined(__x86_64__)
    if (plasma_vnni && nrc == 1) {{ *s = {marker}; return; }}
#endif""",
            )
        ],
    )
