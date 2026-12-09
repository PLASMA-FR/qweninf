"""Read-only GGUF v3 inspection. Tensor payloads stay on disk."""

import os
import struct
from collections import Counter

SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    29: "IQ1_M",
    30: "BF16",
}


def inspect_file(path, identity_only=False, *, payload_file_size=None):
    with path.open("rb") as f:
        size = os.fstat(f.fileno()).st_size

        def unpack(fmt):
            raw = f.read(struct.calcsize("<" + fmt))
            if len(raw) != struct.calcsize("<" + fmt):
                raise ValueError("truncated GGUF header")
            return struct.unpack("<" + fmt, raw)

        def skip(n):
            if n > size - f.tell():
                raise ValueError("GGUF field exceeds file size")
            f.seek(n, 1)

        def string():
            (n,) = unpack("Q")
            if n > min(size - f.tell(), 1 << 24):
                raise ValueError("invalid GGUF string length")
            return f.read(n).decode()

        magic, ver, nt, nk = unpack("4sIQQ")
        if magic != b"GGUF" or ver != 3 or nt > 1_000_000 or nk > 1_000_000:
            raise ValueError("expected GGUF v3")
        meta = {}
        for _ in range(nk):
            key = string()
            (typ,) = unpack("I")
            if typ == 8:
                meta[key] = string()
            elif typ in SIZES:
                if typ == 4:
                    meta[key] = unpack("I")[0]
                else:
                    skip(SIZES[typ])
            elif typ == 9:
                element, count = unpack("IQ")
                if element == 8:
                    if count > (size - f.tell()) // 8:
                        raise ValueError("invalid GGUF string array")
                    for _ in range(count):
                        skip(unpack("Q")[0])
                elif element in SIZES:
                    skip(count * SIZES[element])
                else:
                    raise ValueError("unsupported GGUF array element")
            else:
                raise ValueError("unsupported GGUF metadata type")
            if (
                identity_only
                and "general.name" in meta
                and "general.architecture" in meta
            ):
                return meta
        desc = []
        for _ in range(nt):
            name = string()
            (dims,) = unpack("I")
            if not 1 <= dims <= 4:
                raise ValueError("invalid tensor dimensions")
            shape = unpack("Q" * dims)
            typ, offset = unpack("IQ")
            desc.append((offset, name, shape, TYPES.get(typ, f"ggml_type_{typ}")))
        align = meta.get("general.alignment", 32)
        if not align or align & (align - 1):
            raise ValueError("invalid alignment")
        start = (f.tell() + align - 1) // align * align
        payload_end = size if payload_file_size is None else payload_file_size
        if payload_end < start:
            raise ValueError("incomplete GGUF file")
        desc.sort()
        counts = Counter()
        sizes = Counter()
        active = 0
        experts = int(meta.get("qwen4exp.expert_count", 256))
        selected = int(meta.get("qwen4exp.expert_used_count", 8))
        examples = {}
        for i, (offset, name, shape, kind) in enumerate(desc):
            end = desc[i + 1][0] if i + 1 < len(desc) else payload_end - start
            if offset > end or end + start > payload_end:
                raise ValueError("invalid GGUF tensor offset")
            counts[kind] += 1
            sizes[kind] += end - offset
            if (
                "_exps." in name
                and not name.startswith("blk.40.")
                and shape[-1] == experts
            ):
                active += (end - offset) * selected / experts
            if name.startswith(("blk.0.", "output.", "per_layer_token_embd.")):
                examples[name] = dict(
                    storage_type=kind, shape=shape, span_bytes=end - offset
                )
        return dict(
            name=meta.get("general.name"),
            architecture=meta.get("general.architecture"),
            file=path.name,
            tensor_counts=counts,
            span_bytes=sizes,
            selected_expert_weight_bytes_estimate=round(active),
            examples=examples,
        )
