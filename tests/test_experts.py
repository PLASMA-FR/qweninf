import os
import subprocess
import sys

if __name__ == "__main__":
    outputs = [
        subprocess.check_output(
            [sys.argv[1]], env=dict(os.environ, PLASMA_EXPERTS=mode)
        )
        for mode in ("stock", "direct")
    ]
    if outputs[0] != outputs[1]:
        sys.exit("stock and direct expert graphs produced different output")
    print("validated expert graph hash", outputs[0].decode().strip())
