
import math
import random
from collections import Counter
from fractions import Fraction

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit_aer import AerSimulator


def inverse_qft(n):
    qc = QuantumCircuit(n, name="QFT_dag")
    for i in range(n // 2):
        qc.swap(i, n - i - 1)
    for j in range(n):
        for m in range(j):
            qc.cp(-math.pi / 2 ** (j - m), m, j)
        qc.h(j)
    return qc


def c_amod15(a, power):
    """Controlled multiplication by a^power mod 15 on 4 work qubits.
    a^4 = 1 mod 15 for every valid a, so U^power = U^(power mod 4). This uses
    prior knowledge of the order, which is exactly why this trick doesn't scale."""
    if a not in (2, 4, 7, 8, 11, 13):
        raise ValueError("a must be coprime to 15 and not 1 or 14")
    U = QuantumCircuit(4)
    for _ in range(power % 4):
        if a in (2, 13):
            U.swap(2, 3); U.swap(1, 2); U.swap(0, 1)
        if a in (7, 8):
            U.swap(0, 1); U.swap(1, 2); U.swap(2, 3)
        if a in (4, 11):
            U.swap(1, 3); U.swap(0, 2)
        if a in (7, 11, 13):
            for q in range(4):
                U.x(q)
    g = U.to_gate()
    g.name = f"{a}^{power} mod 15"
    return g.control()


def controlled_modmult_gate(m, N, n):
    """Dense unitary on [control, work0..work_{n-1}]: |y> -> |m*y mod N> if control=1 and y<N."""
    dim = 2 ** (n + 1)
    M = np.zeros((dim, dim))
    for idx in range(dim):
        c, y = idx & 1, idx >> 1
        y2 = (m * y) % N if (c == 1 and y < N) else y
        M[(y2 << 1) | c, idx] = 1
    return UnitaryGate(M, label=f"x{m} mod {N}")


def shor_circuit(N, a, construction="generic", t=None):
    if math.gcd(a, N) != 1:
        raise ValueError("a must be coprime to N")
    n = 4 if construction == "compiled15" else N.bit_length()
    if construction == "compiled15" and N != 15:
        raise ValueError("compiled15 only works for N=15")
    t = t or 2 * n
    cnt, work = QuantumRegister(t, "cnt"), QuantumRegister(n, "work")
    out = ClassicalRegister(t, "meas")
    qc = QuantumCircuit(cnt, work, out)
    qc.h(cnt)
    qc.x(work[0])                                   # work register = |1>
    for q in range(t):
        if construction == "compiled15":
            gate = c_amod15(a, 2 ** q)
        else:
            gate = controlled_modmult_gate(pow(a, 2 ** q, N), N, n)
        qc.append(gate, [cnt[q]] + list(work))
    qc.compose(inverse_qft(t), qubits=list(cnt), inplace=True)
    qc.measure(cnt, out)
    return qc, t


def factors_from_measurement(x, t, N, a):
    """Continued fractions -> order r -> factors. Returns (r, factors or None)."""
    if x == 0:  # phase 0 carries no information about r
        return None, None
    r0 = Fraction(x, 2 ** t).limit_denominator(N).denominator
    for mult in range(1, 6):
        r = r0 * mult
        if pow(a, r, N) == 1:
            if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
                h = pow(a, r // 2, N)
                for f in (math.gcd(h - 1, N), math.gcd(h + 1, N)):
                    if 1 < f < N:
                        return r, tuple(sorted((f, N // f)))
            return r, None
    return None, None


def run_shor(N, a, construction="generic", shots=4096, seed=42):
    qc, t = shor_circuit(N, a, construction)
    sim = AerSimulator()
    tqc = transpile(qc, sim, seed_transpiler=seed)
    counts = sim.run(tqc, shots=shots, seed_simulator=seed).result().get_counts()
    good, found, orders = 0, Counter(), Counter()
    for bs, v in counts.items():
        r, f = factors_from_measurement(int(bs, 2), t, N, a)
        if r:
            orders[r] += v
        if f:
            good += v
            found[f] += v
    return {"counts": counts, "t": t, "success_rate": good / shots,
            "factors": found.most_common(1)[0][0] if found else None,
            "orders": orders, "circuit": qc}
