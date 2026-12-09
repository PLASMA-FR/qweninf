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
