"""Validate the generated Xe specialization without requiring a render node."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path


def validate(directory):
    results = []
    for fmt, stride in (("q4_k", 144), ("q5_k", 176)):
        for activation in ("f16", "f32"):
            for suffix in ("", "_subgroup", "_subgroup_no_shmem"):
                name = f"mul_mat_vec_{fmt}_{activation}_f32{suffix}.spv"
                path = directory / name
                subprocess.run(
                    ["spirv-val", "--target-env", "vulkan1.3", path], check=True
                )
                asm = subprocess.check_output(["spirv-dis", path], text=True)
                # IDs vary with the compiler. Find the specialized branch, its
                # byte stride and the equivalent vector-array index multiplier.
                if not all(
                    re.search(pattern, asm, re.MULTILINE)
                    for pattern in (
                        r"OpDecorate %\S+ SpecId 3$",
                        rf"ArrayStride {stride}$",
                        rf"OpIMul %uint .*%uint_{stride // 16}$",
                    )
                ):
                    raise RuntimeError(
                        f"expected Xe header specialization missing in {name}"
                    )
                results.append(
                    {
                        "file": name,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "stride_bytes": stride,
                        "target_env": "vulkan1.3",
                    }
                )
    return results


if __name__ == "__main__":
    print(json.dumps(validate(Path(sys.argv[1])), indent=2))
