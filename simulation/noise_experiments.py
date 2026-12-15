
import os
import random
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from qiskit import ClassicalRegister, QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error

from algorithms.grover import toy_cipher as tc
from algorithms.shor import shor
from analysis.utils import BASIS, log_many

SEED = 42
FIG = os.path.join("analysis", "figures")
os.makedirs(FIG, exist_ok=True)
GN = 4                               # key bits for Grover noise runs
G_SHOTS, S_SHOTS = 2048, 2048
G_TRIALS, S_TRIALS = 20, 10


def make_noise(p1=0.0, p2=0.0, pro=0.0):
    nm = NoiseModel(basis_gates=BASIS)
    if p1 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p1, 1), ["sx", "x"])
    if p2 > 0:
        nm.add_all_qubit_quantum_error(depolarizing_error(p2, 2), ["cx"])
    if pro > 0:
        nm.add_all_qubit_readout_error(ReadoutError([[1 - pro, pro], [pro, 1 - pro]]))
    return nm


def simulator(nm):
    return AerSimulator(noise_model=nm, method="density_matrix")


def grover_instance(n=GN):
    rng = random.Random(SEED + n)           # same instance as Day 1
    p, k = rng.randrange(2 ** n), rng.randrange(2 ** n)
    c = tc.toy_encrypt(p, k, n)
    marked = set(tc.marked_keys(n, p, c))
    return p, c, marked, tc.optimal_iterations(n, len(marked))


def success_from_counts(counts, marked, shots):
    return sum(v for bs, v in counts.items() if int(bs, 2) in marked) / shots


# ---------------------------------------------------------------- sweeps
def grover_sweep(kind, levels, trials=G_TRIALS):
    n = GN
    p, c, marked, t = grover_instance(n)
    tqc = transpile(tc.grover_circuit(n, p, c, t), basis_gates=BASIS,
                    optimization_level=1, seed_transpiler=SEED)
    out = []
    for lvl in levels:
        sim = simulator(make_noise(**{kind: lvl}))
        vals = [success_from_counts(
                    sim.run(tqc, shots=G_SHOTS, seed_simulator=SEED + i).result().get_counts(),
                    marked, G_SHOTS) for i in range(trials)]
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        log_many(f"noise_grover_{kind}_{lvl}", "grover", f"n{n}_{kind}",
                 {"noise_param": kind, "noise_level": lvl, "mean_success": round(mu, 4),
                  "std_success": round(sd, 4), "trials": trials},
                 shots=G_SHOTS, seed=SEED)
        print(f"Grover n={n} {kind}={lvl}: success {mu:.3f} +/- {sd:.3f}")
        out.append((lvl, mu, sd))
    return out


def shor_sweep(levels, trials=S_TRIALS):
    N, a = 15, 7
    qc, t = shor.shor_circuit(N, a, "compiled15", t=6)
    tqc = transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED)
    out = []
    for lvl in levels:
        sim = simulator(make_noise(p1=lvl / 10, p2=lvl))
        vals = []
        for i in range(trials):
            counts = sim.run(tqc, shots=S_SHOTS, seed_simulator=SEED + i).result().get_counts()
            good = sum(v for bs, v in counts.items()
                       if shor.factors_from_measurement(int(bs, 2), t, N, a)[1])
            vals.append(good / S_SHOTS)
        mu, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        log_many(f"noise_shor15_p2_{lvl}", "shor", "compiled15_t6",
                 {"noise_param": "p2 (p1=p2/10)", "noise_level": lvl,
                  "mean_success": round(mu, 4), "std_success": round(sd, 4), "trials": trials},
                 shots=S_SHOTS, seed=SEED)
        print(f"Shor N=15 p2={lvl}: success {mu:.3f} +/- {sd:.3f}")
        out.append((lvl, mu, sd))
    return out


def plot_panel(ax, data, title, xlabel, baseline=None):
    xs = range(len(data))
    ax.errorbar(xs, [d[1] for d in data], yerr=[d[2] for d in data], fmt="o-", capsize=3)
    ax.set_xticks(list(xs))
    ax.set_xticklabels([str(d[0]) for d in data], rotation=45)
    if baseline is not None:
        ax.axhline(baseline, color="gray", ls=":", label="random guess")
        ax.legend()
    ax.set_title(title); ax.set_xlabel(xlabel); ax.set_ylabel("success probability")
    ax.set_ylim(0, 1.02); ax.grid(alpha=.3)


def sweeps():
    _, _, marked, _ = grover_instance()
    base = len(marked) / 2 ** GN
    r_p2 = grover_sweep("p2", [0, 1e-4, 3e-4, 1e-3, 2e-3, 5e-3, 1e-2])
    r_p1 = grover_sweep("p1", [0, 1e-4, 1e-3, 3e-3, 1e-2, 3e-2])
    r_ro = grover_sweep("pro", [0, 0.005, 0.01, 0.02, 0.05, 0.1])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    plot_panel(ax[0], r_p2, "2-qubit (CX) depolarizing", "p2", base)
    plot_panel(ax[1], r_p1, "1-qubit depolarizing", "p1", base)
    plot_panel(ax[2], r_ro, "Readout error", "p_readout", base)
    fig.suptitle(f"Grover n={GN}: success vs noise ({G_TRIALS} trials, mean +/- std)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "grover_noise.png"), dpi=150); plt.close(fig)

    r_s = shor_sweep([0, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2])
    fig, ax = plt.subplots(figsize=(6, 4))
    plot_panel(ax, r_s, "Shor N=15 (compiled, 6 counting qubits)", "p2 (p1 = p2/10)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "shor_noise.png"), dpi=150); plt.close(fig)


# ------------------------------------------------------------- mitigation
def unmeasured_transpiled(n, p, c, t):
    qc = tc.grover_circuit(n, p, c, t).remove_final_measurements(inplace=False)
    return transpile(qc, basis_gates=BASIS, optimization_level=1, seed_transpiler=SEED)


def add_measure(u, n):
    m = u.copy()
    m.add_register(ClassicalRegister(n, "out"))
    m.measure(list(range(n)), list(range(n)))     # key qubits are the first n
    return m


def folded(u, k):
    """Global unitary folding: U -> U (U^-1 U)^k, noise scale factor 2k+1."""
    f, uinv = u.copy(), u.inverse()
    for _ in range(k):
        f.compose(uinv, inplace=True)
        f.compose(u, inplace=True)
    return transpile(f, basis_gates=BASIS, optimization_level=0)   # level 0: no cancelling


def zne_extrapolate(lams, ps, floor):
    lams, ps = np.array(lams, float), np.array(ps, float)
    lin = float(np.polyval(np.polyfit(lams, ps, 1), 0.0))
    y = ps - floor
    if np.all(y > 0):
        slope, intercept = np.polyfit(lams, np.log(y), 1)
        expo = float(floor + np.exp(intercept))
    else:
        expo = float("nan")
    return float(np.clip(lin, 0, 1)), float(np.clip(expo, 0, 1))


def readout_calibration(n, nm, shots=8192):
    sim, dim = simulator(nm), 2 ** n
    A = np.zeros((dim, dim))
    for i in range(dim):
        cal = QuantumCircuit(n, n)
        for b in range(n):
            if (i >> b) & 1:
                cal.x(b)
        cal.measure(range(n), range(n))
        cal = transpile(cal, basis_gates=BASIS, optimization_level=0)
        counts = sim.run(cal, shots=shots, seed_simulator=SEED + i).result().get_counts()
        for bs, v in counts.items():
            A[int(bs, 2), i] += v / shots
    return A


def mitigate_readout(counts, A, n, shots):
    pv = np.zeros(2 ** n)
    for bs, v in counts.items():
        pv[int(bs, 2)] += v / shots
    q = np.clip(np.linalg.solve(A, pv), 0, None)
    return q / q.sum()


def mitigation(trials=10, shots=4096):
    n = GN
    p, c, marked, t = grover_instance(n)
    floor = len(marked) / 2 ** n
    u = unmeasured_transpiled(n, p, c, t)

    # ---- ZNE (gate noise) ----
    circs = [add_measure(folded(u, k), n) for k in (0, 1, 2)]      # lambda = 1, 3, 5
    sim = simulator(make_noise(p1=1e-4, p2=1e-3))
    ideal = success_from_counts(simulator(make_noise()).run(circs[0], shots=shots, seed_simulator=SEED)
                                .result().get_counts(), marked, shots)
    raw, lin, expo = [], [], []
    for tr in range(trials):
        ps = [success_from_counts(
                  sim.run(cr, shots=shots, seed_simulator=SEED + 100 * tr + j).result().get_counts(),
                  marked, shots) for j, cr in enumerate(circs)]
        l, e = zne_extrapolate([1, 3, 5], ps, floor)
        raw.append(ps[0]); lin.append(l); expo.append(e)
    zres = {"ideal": ideal, "noisy": np.mean(raw), "zne_linear": np.mean(lin), "zne_exp": np.nanmean(expo)}
    zstd = {"noisy": np.std(raw, ddof=1), "zne_linear": np.std(lin, ddof=1), "zne_exp": np.nanstd(expo, ddof=1)}
    print("ZNE:", {k: round(float(v), 3) for k, v in zres.items()})
    log_many("mitigation_zne_p2_1e-3", "grover", f"n{n}_zne",
             {"ideal": round(ideal, 4), "noisy": round(zres["noisy"], 4),
              "zne_linear": round(zres["zne_linear"], 4), "zne_exp": round(float(zres["zne_exp"]), 4),
              "executions_per_estimate": 3, "noise_scale_factors": "1,3,5"},
             shots=shots, seed=SEED, notes="p1=1e-4 p2=1e-3; own global-folding ZNE")

    try:                                     # cross-check with Mitiq (optional)
        from mitiq import zne

        def executor(circ):
            m = add_measure(transpile(circ, basis_gates=BASIS, optimization_level=0), n)
            return success_from_counts(sim.run(m, shots=shots, seed_simulator=SEED).result().get_counts(),
                                       marked, shots)
        fac = zne.inference.ExpFactory(scale_factors=[1, 3, 5], asymptote=floor)
        mval = zne.execute_with_zne(u, executor, factory=fac, scale_noise=zne.scaling.fold_global)
        print(f"Mitiq ZNE (single run): {float(mval):.3f}")
        log_many("mitigation_zne_mitiq", "grover", f"n{n}_mitiq",
                 {"mitiq_zne_exp": round(float(mval), 4)}, shots=shots, seed=SEED, notes="single run")
    except Exception as e:                   # noqa: BLE001
        print("Mitiq cross-check skipped:", type(e).__name__, str(e)[:120])

    # ---- readout mitigation ----
    nm = make_noise(p1=1e-5, p2=1e-4, pro=0.05)
    sim_r = simulator(nm)
    meas = add_measure(u, n)
    A = readout_calibration(n, nm)
    r_raw, r_mit = [], []
    for tr in range(trials):
        counts = sim_r.run(meas, shots=shots, seed_simulator=SEED + tr).result().get_counts()
        r_raw.append(success_from_counts(counts, marked, shots))
        q = mitigate_readout(counts, A, n, shots)
        r_mit.append(float(sum(q[k] for k in marked)))
    print(f"Readout (p=0.05): ideal {ideal:.3f} raw {np.mean(r_raw):.3f} mitigated {np.mean(r_mit):.3f}")
    log_many("mitigation_readout_p0.05", "grover", f"n{n}_readout",
             {"ideal": round(ideal, 4), "noisy": round(float(np.mean(r_raw)), 4),
              "mitigated": round(float(np.mean(r_mit)), 4), "calibration_circuits": 2 ** n},
             shots=shots, seed=SEED, notes="p1=1e-5 p2=1e-4 pro=0.05")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    names = ["ideal", "noisy", "ZNE lin", "ZNE exp"]
    vals = [ideal, zres["noisy"], zres["zne_linear"], zres["zne_exp"]]
    errs = [0, zstd["noisy"], zstd["zne_linear"], zstd["zne_exp"]]
    ax[0].bar(names, vals, yerr=errs, capsize=3); ax[0].set_ylim(0, 1.05)
    ax[0].set_title("ZNE (p2=1e-3): 3 executions per estimate"); ax[0].set_ylabel("success probability")
    ax[1].bar(["ideal", "noisy", "mitigated"], [ideal, np.mean(r_raw), np.mean(r_mit)],
              yerr=[0, np.std(r_raw, ddof=1), np.std(r_mit, ddof=1)], capsize=3); ax[1].set_ylim(0, 1.05)
    ax[1].set_title("Readout mitigation (p_ro=0.05): +16 calibration circuits")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "mitigation.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "sweeps"):
        sweeps()
    if which in ("all", "mitigation"):
        mitigation()
    print("Done. Data: datasets/results.csv | Figures: analysis/figures/")
