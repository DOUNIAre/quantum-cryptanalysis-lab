"""Day 1 experiments. Run from the repo root:
   python -m simulation.day1_experiments            (all)
   python -m simulation.day1_experiments grover     (Grover only)
   python -m simulation.day1_experiments shor       (Shor only)
"""
import os
import random
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from algorithms.grover import toy_cipher as tc
from algorithms.shor import shor
from analysis.utils import log_many, count_resources

SEED, SHOTS = 42, 4096
FIG = os.path.join("analysis", "figures")
os.makedirs(FIG, exist_ok=True)


def grover_scaling():
    ns, grover_q, classical_q, theory_q, succ = [], [], [], [], []
    for n in range(3, 9):
        rng = random.Random(SEED + n)
        p, k = rng.randrange(2 ** n), rng.randrange(2 ** n)
        c = tc.toy_encrypt(p, k, n)
        M = len(tc.marked_keys(n, p, c))
        t = tc.optimal_iterations(n, M)
        t0 = time.time()
        res = tc.run_grover(n, p, c, t, SHOTS, SEED)
        theory = tc.theoretical_success(n, M, t)
        cl = tc.classical_baseline(n, p, c, 1000, SEED)
        r = count_resources(res["circuit"])
        log_many(f"grover_scaling_n{n}", "grover", f"toy_cipher_n{n}_rounds{tc.ROUNDS}",
                 {"key_bits": n, "valid_keys_M": M, "iterations": t,
                  "measured_success": round(res["success"], 4),
                  "theoretical_success": round(theory, 4),
                  "classical_avg_queries": cl, "circuit_qubits": r["qubits"],
                  "depth": r["depth"], "gates": r["gates"], "cx": r["cx"]},
                 shots=SHOTS, seed=SEED, notes=f"plaintext={p} key={k} ciphertext={c}")
        print(f"n={n} M={M} iters={t} success={res['success']:.3f} (theory {theory:.3f}) "
              f"classical~{cl:.1f} | qubits={r['qubits']} depth={r['depth']} cx={r['cx']} "
              f"[{time.time() - t0:.1f}s]")
        ns.append(n); grover_q.append(t); classical_q.append(cl)
        theory_q.append(0.785 * (2 ** n / M) ** 0.5); succ.append(res["success"])

    plt.figure(figsize=(6, 4))
    plt.semilogy(ns, classical_q, "o-", label="classical exhaustive (avg)")
    plt.semilogy(ns, grover_q, "s-", label="Grover oracle calls")
    plt.semilogy(ns, theory_q, "--", label="(pi/4) sqrt(N/M)")
    plt.xlabel("key bits n"); plt.ylabel("queries"); plt.legend(); plt.grid(alpha=.3)
    plt.title("Grover vs classical search (toy cipher)")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "grover_scaling.png"), dpi=150); plt.close()


def grover_iteration_sweep(n=6):
    rng = random.Random(SEED + 100)
    p, k = rng.randrange(2 ** n), rng.randrange(2 ** n)
    c = tc.toy_encrypt(p, k, n)
    M = len(tc.marked_keys(n, p, c))
    topt = tc.optimal_iterations(n, M)
    ts = list(range(0, 2 * topt + 3))
    meas, theo = [], []
    for t in ts:
        res = tc.run_grover(n, p, c, t, SHOTS, SEED)
        meas.append(res["success"]); theo.append(tc.theoretical_success(n, M, t))
        log_many(f"grover_iter_sweep_n{n}_t{t}", "grover", f"n{n}",
                 {"iterations": t, "measured_success": round(res["success"], 4),
                  "theoretical_success": round(theo[-1], 4)}, shots=SHOTS, seed=SEED)
    print("iteration sweep:", [round(m, 2) for m in meas])
    plt.figure(figsize=(6, 4))
    plt.plot(ts, meas, "o", label="measured")
    plt.plot(ts, theo, "-", label="theory sin^2((2t+1)theta)")
    plt.axvline(topt, color="gray", ls=":", label=f"optimal t={topt}")
    plt.xlabel("Grover iterations"); plt.ylabel("P(valid key)"); plt.legend(); plt.grid(alpha=.3)
    plt.title(f"Grover over-rotation (n={n}, M={M})")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "grover_iteration_sweep.png"), dpi=150); plt.close()


# (N, a, construction, count resources?)
SHOR_CASES = [(15, 7, "compiled15", True), (15, 7, "generic", True),
              (21, 2, "generic", True), (35, 2, "generic", False)]


def shor_experiments():
    for N, a, cons, want_res in SHOR_CASES:
        t0 = time.time()
        res = shor.run_shor(N, a, cons, SHOTS, SEED)
        qc = res["circuit"]
        metrics = {"N": N, "a": a, "counting_qubits": res["t"], "total_qubits": qc.num_qubits,
                   "success_rate": round(res["success_rate"], 4),
                   "factors": str(res["factors"]), "orders_seen": str(dict(res["orders"].most_common(3)))}
        if want_res:
            r = count_resources(qc, optimization_level=0)
            metrics.update({"depth": r["depth"], "gates": r["gates"], "cx": r["cx"]})
        log_many(f"shor_N{N}_a{a}_{cons}", "shor", cons, metrics, shots=SHOTS, seed=SEED)
        print(f"N={N} a={a} [{cons}] factors={res['factors']} success={res['success_rate']:.3f} "
              f"qubits={qc.num_qubits} orders={dict(res['orders'].most_common(3))} "
              f"{metrics.get('cx', '')} cx [{time.time() - t0:.1f}s]")
        if (N, cons) == (15, "compiled15"):
            top = res["counts"]; items = sorted(top.items(), key=lambda kv: -kv[1])[:12]
            plt.figure(figsize=(7, 4))
            plt.bar([f"{int(b, 2)}/{2 ** res['t']}" for b, _ in items], [v for _, v in items])
            plt.xticks(rotation=60); plt.ylabel("shots"); plt.title("Shor N=15, a=7: top outcomes (phase = x/2^t)")
            plt.tight_layout(); plt.savefig(os.path.join(FIG, "shor_15_hist.png"), dpi=150); plt.close()


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "grover"):
        grover_scaling(); grover_iteration_sweep()
    if which in ("all", "shor"):
        shor_experiments()
    print("Done. Raw data: datasets/results.csv | Figures: analysis/figures/")
