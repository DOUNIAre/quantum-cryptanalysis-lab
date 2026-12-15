
import csv
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join("datasets", "security_estimates.csv")
FIG = os.path.join("analysis", "figures", "security_estimates.png")


def rsa_ge2019(n):          # Gidney & Ekera 2019, abstract circuit model (arXiv:1905.09749)
    lg = math.log2(n)
    return 3 * n + 0.002 * n * lg, 0.3 * n ** 3 + 0.0005 * n ** 3 * lg


def ecc_roetteler(n):       # Roetteler et al. 2017 -- VERIFY against arXiv:1706.06752
    lg = math.log2(n)
    return 9 * n + 2 * math.ceil(lg) + 10, (448 * lg + 4090) * n ** 3


def grover_log2(k):         # log2(avg classical evaluations), log2(Grover iterations)
    return k - 1, math.log2(math.pi / 4) + k / 2


rows = []
for n, lvl in [(2048, "112"), (3072, "128")]:
    q, tof = rsa_ge2019(n)
    rows.append({"system": f"RSA-{n}", "classical_security_bits(SP800-57)": lvl, "quantum_algorithm": "Shor",
                 "logical_qubits_abstract": round(q), "toffoli_gates": f"{tof:.2e}",
                 "source": "Gidney&Ekera 2019 formula 3n+0.002n lg n; 0.3n^3+0.0005n^3 lg n"})
q, tof = ecc_roetteler(256)
rows.append({"system": "ECC P-256", "classical_security_bits(SP800-57)": "128", "quantum_algorithm": "Shor (ECDLP)",
             "logical_qubits_abstract": round(q), "toffoli_gates": f"{tof:.2e}",
             "source": "Roetteler et al. 2017 (VERIFY)"})
for k in (128, 192, 256):
    c, g = grover_log2(k)
    rows.append({"system": f"AES-{k}", "classical_security_bits(SP800-57)": str(k),
                 "quantum_algorithm": "Grover", "logical_qubits_abstract": "~3,000-7,000 (all AES sizes)",
                 "toffoli_gates": f"2^{g:.1f} sequential oracle calls vs 2^{c} classical",
                 "source": "Grassl et al. 2016; Jaques et al. 2020 (MAXDEPTH)"})

os.makedirs("datasets", exist_ok=True)
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
print("Physical-qubit context: Gidney&Ekera 2019: ~20M noisy qubits, ~8 h; "
      "Gidney 2025: <1M noisy qubits, <1 week (0.1% gate error, 1 us surface-code cycle).")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ks = list(range(32, 257, 8))
ax[0].plot(ks, [grover_log2(k)[0] for k in ks], label="classical exhaustive")
ax[0].plot(ks, [grover_log2(k)[1] for k in ks], label="Grover (sequential oracle calls)")
ax[0].set_xlabel("key bits k"); ax[0].set_ylabel("log2(queries)"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Grover halves the exponent (not the problem)")
ns = [512, 1024, 2048, 3072, 4096]
ax[1].semilogy(ns, [rsa_ge2019(n)[1] for n in ns], "o-", label="RSA n bits (GE2019)")
ax[1].semilogy([160, 224, 256, 384], [ecc_roetteler(n)[1] for n in (160, 224, 256, 384)], "s-",
               label="ECC n bits (Roetteler, verify)")
ax[1].set_xlabel("modulus / curve bits"); ax[1].set_ylabel("Toffoli gates"); ax[1].legend(); ax[1].grid(alpha=.3)
ax[1].set_title("Shor: polynomial, but huge")
fig.tight_layout(); fig.savefig(FIG, dpi=150)
print("saved", OUT, FIG)
