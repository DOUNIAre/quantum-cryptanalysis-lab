
import csv
import os
from datetime import datetime, timezone

from qiskit import transpile

RESULTS = os.path.join(os.path.dirname(__file__), "..", "datasets", "results.csv")
FIELDS = ["exp_id", "timestamp", "algorithm", "config", "metric", "value", "shots", "seed", "notes"]
BASIS = ["rz", "sx", "x", "cx"]


def log(exp_id, algorithm, config, metric, value, shots="", seed="", notes=""):
    """Append one raw measurement (long format: one row per metric)."""
    os.makedirs(os.path.dirname(RESULTS), exist_ok=True)
    new = not os.path.exists(RESULTS)
    with open(RESULTS, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(FIELDS)
        w.writerow([exp_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    algorithm, config, metric, value, shots, seed, notes])


def log_many(exp_id, algorithm, config, metrics, shots="", seed="", notes=""):
    for k, v in metrics.items():
        log(exp_id, algorithm, config, k, v, shots, seed, notes)


def count_resources(qc, optimization_level=1, seed=1234):
    """Transpile to {rz, sx, x, cx} and report qubits, depth, gate counts."""
    t = transpile(qc, basis_gates=BASIS, optimization_level=optimization_level,
                  seed_transpiler=seed)
    ops = {k: v for k, v in t.count_ops().items() if k not in ("measure", "barrier")}
    return {"qubits": t.num_qubits, "depth": t.depth(),
            "gates": sum(ops.values()), "cx": ops.get("cx", 0)}
