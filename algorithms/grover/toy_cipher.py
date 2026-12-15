
import math
import random

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator

ROUNDS = 2


def toy_encrypt(p, k, n, rounds=ROUNDS):
    x = [(p >> i) & 1 for i in range(n)]
    kb = [(k >> i) & 1 for i in range(n)]
    for r in range(rounds):
        x = [x[i] ^ kb[(i + r) % n] for i in range(n)]
        for i in range(n):
            x[i] ^= x[(i + 1) % n] & x[(i + 2) % n]
    return sum(b << i for i, b in enumerate(x))


def marked_keys(n, p, c, rounds=ROUNDS):
    """All keys consistent with (p, c). Can be >1 because k -> E_k(p) is not injective."""
    return [k for k in range(2 ** n) if toy_encrypt(p, k, n, rounds) == c]


def _cipher_gates(qc, key, st, n, rounds):
    for r in range(rounds):
        for i in range(n):
            qc.cx(key[(i + r) % n], st[i])
        for i in range(n):
            qc.ccx(st[(i + 1) % n], st[(i + 2) % n], st[i])


def build_oracle(n, p, c, rounds=ROUNDS):
    key = QuantumRegister(n, "k")
    st = QuantumRegister(n, "s")
    enc = QuantumCircuit(key, st, name="Enc")
    for i in range(n):
        if (p >> i) & 1:
            enc.x(st[i])                      # load known plaintext
    _cipher_gates(enc, key, st, n, rounds)

    orc = QuantumCircuit(key, st, name="Oracle")
    orc.compose(enc, inplace=True)            # compute E_k(p) into st
    flips = [st[i] for i in range(n) if not (c >> i) & 1]
    if flips:
        orc.x(flips)
    orc.h(st[n - 1])                          # multi-controlled Z on "st == c"
    orc.mcx([st[i] for i in range(n - 1)], st[n - 1])
    orc.h(st[n - 1])
    if flips:
        orc.x(flips)
    orc.compose(enc.inverse(), inplace=True)  # uncompute
    return orc


def build_diffusion(n):
    d = QuantumCircuit(n, name="Diffusion")
    d.h(range(n))
    d.x(range(n))
    d.h(n - 1)
    d.mcx(list(range(n - 1)), n - 1)
    d.h(n - 1)
    d.x(range(n))
    d.h(range(n))
    return d


def optimal_iterations(n, m):
    theta = math.asin(math.sqrt(m / 2 ** n))
    return max(1, int(round(math.pi / (4 * theta) - 0.5)))


def theoretical_success(n, m, t):
    theta = math.asin(math.sqrt(m / 2 ** n))
    return math.sin((2 * t + 1) * theta) ** 2


def grover_circuit(n, p, c, iterations, rounds=ROUNDS):
    key = QuantumRegister(n, "k")
    st = QuantumRegister(n, "s")
    out = ClassicalRegister(n, "out")
    qc = QuantumCircuit(key, st, out)
    qc.h(key)
    orc = build_oracle(n, p, c, rounds)
    dif = build_diffusion(n)
    for _ in range(iterations):
        qc.compose(orc, qubits=list(key) + list(st), inplace=True)
        qc.compose(dif, qubits=list(key), inplace=True)
    qc.measure(key, out)
    return qc


def run_grover(n, p, c, iterations, shots=4096, seed=42, noise_model=None, rounds=ROUNDS):
    qc = grover_circuit(n, p, c, iterations, rounds)
    sim = AerSimulator(noise_model=noise_model)
    tqc = transpile(qc, sim, seed_transpiler=seed)
    counts = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()
    marked = set(marked_keys(n, p, c, rounds))
    hits = sum(v for bs, v in counts.items() if int(bs, 2) in marked)
    top = int(max(counts, key=counts.get), 2)
    return {"counts": counts, "success": hits / shots, "top_key": top,
            "top_is_valid": top in marked, "circuit": qc}


def classical_baseline(n, p, c, trials=1000, seed=42, rounds=ROUNDS):
    """Average number of cipher evaluations for random-order exhaustive search."""
    rng = random.Random(seed)
    marked = set(marked_keys(n, p, c, rounds))
    N = 2 ** n
    total = 0
    for _ in range(trials):
        order = list(range(N))
        rng.shuffle(order)
        for q, k in enumerate(order, 1):
            if k in marked:
                total += q
                break
    return total / trials
