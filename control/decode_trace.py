"""Summarize opt-in CPU graph timing and the matrices touched by actual routing."""

from collections import defaultdict
import statistics


def parse_trace(path):
    graphs = []
    current = {}
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("PLASMA_TRACE "):
            continue
        _, width, group, calls, elapsed, active, expanded = line.split()
        if group == "other":
            current = {"width": int(width), "ops": {}}
            graphs.append(current)
        if not current:
            continue
        current["ops"][group] = dict(
            calls=int(calls),
            us=int(elapsed),
            matrix_bytes=int(active),
            per_column_bytes=int(expanded),
        )
    groups = defaultdict(list)
    for graph in graphs:
        ops = graph["ops"]
        width = graph["width"]
        if not 1 <= width <= 6 or "expert" not in ops:
            continue
        # Ignore prefill tails and graph setup. A Qwen4 target forward evaluates
        # 40 MoE layers. Its MTP model evaluates a single extra layer.
        if "router" not in ops or ops["expert"]["calls"] not in (3, 120):
            continue
        layers = ops["expert"]["calls"] // 3
        if (
            layers not in (1, 40)
            or ops["router"]["per_column_bytes"]
            != width * ops["router"]["matrix_bytes"]
        ):
            continue
        label = "target" if layers == 40 else "mtp"
        if label == "target" and ops.get("head", {}).get(
            "per_column_bytes"
        ) != width * ops.get("head", {}).get("matrix_bytes", 0):
            continue
        groups[f"{label}_{width}"].append(ops)
    result = {}
    for key, graphs in groups.items():
        totals = {}
        for name in sorted(set().union(*graphs)):
            totals[name] = {
                field: statistics.mean(g.get(name, {}).get(field, 0) for g in graphs)
                for field in ("calls", "us", "matrix_bytes", "per_column_bytes")
            }
        result[key] = {"graphs": len(graphs), "mean_per_graph": totals}
    if not result:
        raise RuntimeError("no complete Qwen4 CPU graph traces in server log")
    return result
