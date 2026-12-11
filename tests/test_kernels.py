import json
import os
import subprocess
import sys

if __name__ == "__main__":
    flags = open("/proc/cpuinfo").read()
    ref = None
    for rows, dot in [
        ("stock", "stock"),
        ("avx2", "stock"),
        ("avx512", "stock"),
        ("stock", "vnni"),
    ]:
        if rows != "stock" and ("avx512bw" if rows == "avx512" else rows) not in flags:
            continue
        if dot == "vnni" and "avx512_vnni" not in flags:
            continue
        out = json.loads(
            subprocess.check_output(
                [sys.argv[1]], env=dict(os.environ, PLASMA_ROWS=rows, PLASMA_DOT=dot)
            )
        )
        bits = (out["dot_hash"], out["row_hash"], out["xs_hash"], out["s_hash"])
        if ref is None:
            ref = bits
        if bits != ref:
            raise SystemExit(f"bit mismatch for {rows}/{dot}: {bits} vs {ref}")
        print(rows, dot, json.dumps(out))
