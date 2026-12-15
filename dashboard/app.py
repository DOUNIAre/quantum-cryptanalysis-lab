import os
import random
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from algorithms.grover import toy_cipher as tc    # noqa: E402
from algorithms.shor import shor                   # noqa: E402

st.set_page_config(page_title="Quantum Cryptanalysis Lab", layout="wide")
st.title("Quantum Cryptanalysis Laboratory")
st.caption("Simulations on classical hardware. Small-scale demonstrations are NOT attacks on real RSA/AES.")

path = "datasets/results.csv"
df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def table(prefix):
    d = df[df["exp_id"].str.startswith(prefix)]
    return d.pivot_table(index="exp_id", columns="metric", values="value", aggfunc="last") if len(d) else d


def fig(name):
    p = os.path.join("analysis", "figures", name)
    if os.path.exists(p):
        st.image(p)


t_over, t_gro, t_sho, t_noi, t_sec = st.tabs(["Overview", "Grover", "Shor", "Noise & mitigation", "Security implications"])

with t_over:
    st.markdown("""
**Research question:** how do quantum algorithms affect classical cryptography, and what do noise and
resource requirements imply for real attacks?

Modules: **Shor** (RSA/ECC), **Grover** (symmetric keys), **Noise** (robustness), **Resources** (qubits/gates/depth).
""")

with t_gro:
    st.subheader("Measured scaling (toy cipher)")
    st.dataframe(table("grover_scaling_n"))
    fig("grover_scaling.png"); fig("grover_iteration_sweep.png")
    st.subheader("Run it live")
    n = st.slider("Key bits", 3, 7, 4)
    rng = random.Random(42 + n)
    p, k = rng.randrange(2 ** n), rng.randrange(2 ** n)
    c = tc.toy_encrypt(p, k, n)
    M = len(tc.marked_keys(n, p, c)); topt = tc.optimal_iterations(n, M)
    t = st.slider("Grover iterations", 0, 2 * topt + 2, topt)
    if st.button("Run Grover"):
        res = tc.run_grover(n, p, c, t, 2048, 42)
        series = pd.Series({k2: 0 for k2 in range(2 ** n)}, dtype=float)
        for bs, v in res["counts"].items():
            series[int(bs, 2)] = v
        st.bar_chart(series)
        st.write(f"Valid keys: {M} | P(valid key) = {res['success']:.3f} | "
                 f"theory = {tc.theoretical_success(n, M, t):.3f}")

with t_sho:
    st.subheader("Shor results")
    st.dataframe(table("shor_N"))
    fig("shor_15_hist.png")
    N = st.selectbox("N", [15, 21, 35])
    a = {15: 7, 21: 2, 35: 2}[N]
    cons = "compiled15" if N == 15 and st.checkbox("Use compiled N=15 circuit", True) else "generic"
    if st.button("Run Shor"):
        res = shor.run_shor(N, a, cons, 2048, 42)
        st.write(f"a={a}, factors = {res['factors']}, success rate = {res['success_rate']:.3f}, "
                 f"qubits = {res['circuit'].num_qubits}, orders seen = {dict(res['orders'].most_common(3))}")

with t_noi:
    fig("grover_noise.png"); fig("shor_noise.png"); fig("mitigation.png")
    st.dataframe(table("mitigation_"))

with t_sec:
    sp = "datasets/security_estimates.csv"
    if os.path.exists(sp):
        st.dataframe(pd.read_csv(sp))
    fig("security_estimates.png")
    st.markdown("Physical cost context: Gidney & Ekerå 2019 (~20M noisy qubits, ~8 h) and Gidney 2025 "
                "(<1M noisy qubits, <1 week), under 0.1% gate error and 1 µs surface-code cycles.")
