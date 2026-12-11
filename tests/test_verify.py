import os
import subprocess
import sys


def graph(mode):
    env = dict(os.environ, PLASMA_VERIFY=mode)
    env.pop("PLASMA_DRAFT_VOCAB", None)
    if mode == "fused":
        env["PLASMA_DRAFT_VOCAB"] = "32768"
    return subprocess.check_output([sys.argv[1]], env=env)


if graph("stock") != graph("fused"):
    sys.exit("Q4_K/Q5_K/Q6_K verifier differs from the original graph")
