"""Shor N=15 noise study with metrics that can resolve noise, plus null baselines.
   python -m simulation.shor_noise
"""
import os
from fractions import Fraction

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import transpile

from algorithms.shor import shor
from analysis.utils import BASIS, log_many
from simulation.noise_experiments import FIG, S_SHOTS, S_TRIALS, SEED, make_noise, simulator

N, A, T = 15, 7, 6


def true_order(a, n):
    r = 1
    while pow(a, r, n) != 1:
        r += 1
    return r


def null_baselines():
    """Score of a uniformly random outcome. Any real result must beat this."""
    for n_, a_, t_ in [(15, 7, 6), (15, 7, 8), (21, 2, 10), (35, 2, 12)]:
        r = true_order(a_, n_)
        full = sum(1 for x in range(2 ** t_) if shor.factors_from_measurement(x, t_, n_, a_)[1]) / 2 ** t_
        strict = sum(1 for x in range(1, 2 ** t_)
                     if Fraction(x, 2 ** t_).limit_denominator(n_).denominator == r) / 2 ** t_
        print(f"NULL N={n_} a={a_} t={t_}: random-x factor success={full:.3f}, strict order success={strict:.3f}")
        log_many(f"shor_null_N{n_}_t{t_}", "shor", "null_baseline",
                 {"N": n_, "a": a_, "t": t_, "random_x_factor_success": round(full, 4),
                  "random_x_strict_order_success": round(strict, 4)})
    return


def run():
    qc, t = shor.shor_circuit(N, A, "compiled15", t=T)
    tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED)
    print("transpiled CX count:", tqc.count_ops().get("cx", 0))
    ref_shots = 200000
    ref = simulator(make_noise()).run(tqc, shots=ref_shots, seed_simulator=SEED).result().get_counts()
    p_ideal = {int(b, 2): v / ref_shots for b, v in ref.items()}
    support = {x for x, pv in p_ideal.items() if pv > 0.01}
    r_true = true_order(A, N)
    print("ideal support:", sorted(support))
    null_full = sum(1 for x in range(2 ** T) if shor.factors_from_measurement(x, T, N, A)[1]) / 2 ** T
    null_peak = len(support) / 2 ** T

    def metrics(counts):
        emp = {int(b, 2): v / S_SHOTS for b, v in counts.items()}
        peak = sum(v for x, v in emp.items() if x in support)
        tv = 0.5 * sum(abs(emp.get(k, 0) - p_ideal.get(k, 0)) for k in set(emp) | set(p_ideal))
        strict = sum(v for x, v in emp.items()
                     if x > 0 and Fraction(x, 2 ** T).limit_denominator(N).denominator == r_true)
        full = sum(v for x, v in emp.items() if shor.factors_from_measurement(x, T, N, A)[1])
        return peak, tv, strict, full

    levels = [0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    names = ["peak_mass", "tv_distance", "strict_order_success", "factor_success"]
    summary = []
    for lvl in levels:
        sim = simulator(make_noise(p1=lvl / 10, p2=lvl))
        rows = np.array([metrics(sim.run(tqc, shots=S_SHOTS, seed_simulator=SEED + i)
                                 .result().get_counts()) for i in range(S_TRIALS)])
        mu, sd = rows.mean(axis=0), rows.std(axis=0, ddof=1)
        log_many(f"noise_shor15_v2_p2_{lvl}", "shor", "compiled15_t6",
                 {**{f"{n}_mean": round(float(m), 4) for n, m in zip(names, mu)},
                  **{f"{n}_std": round(float(s), 4) for n, s in zip(names, sd)},
                  "noise_level": lvl, "trials": S_TRIALS, "null_factor_success": round(null_full, 4),
                  "null_peak_mass": round(null_peak, 4)}, shots=S_SHOTS, seed=SEED)
        print(f"p2={lvl}: " + " | ".join(f"{n}={m:.3f}+/-{s:.3f}" for n, m, s in zip(names, mu, sd)))
        summary.append((lvl, mu, sd))

    xs = range(len(levels))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for j, (lab, key) in enumerate([("peak mass", 0), ("strict order recovery", 2), ("factor success (full post-proc)", 3)]):
        ax.errorbar(xs, [s[1][key] for s in summary], yerr=[s[2][key] for s in summary],
                    fmt="o-", capsize=3, label=lab)
    ax.axhline(null_full, color="gray", ls="--", label=f"null: random x, factor success ({null_full:.2f})")
    ax.axhline(null_peak, color="gray", ls=":", label=f"null: random x, peak mass ({null_peak:.3f})")
    ax.set_xticks(list(xs)); ax.set_xticklabels([str(l) for l in levels], rotation=45)
    ax.set_xlabel("p2 (p1 = p2/10)"); ax.set_ylabel("probability"); ax.set_ylim(0, 1.02)
    ax.set_title("Shor N=15: which metric resolves noise?"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "shor_noise.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    null_baselines()
    run()
    print("Done.")
