"""Algoritmo de Frank-Wolfe para o roteamento com atraso de Kleinrock.

Em redes de comunicação o método é conhecido como *flow deviation* (Fratta, Gerla e
Kleinrock, 1973). Cada iteração:

1. lineariza ``Phi`` no ponto atual; o subproblema linear resultante se decompõe em
   caminhos mínimos com comprimentos ``dPhi/df_a`` (roteamento tudo-ou-nada);
2. faz busca linear exata no segmento entre o ponto atual e esse vértice, restrita
   ao intervalo em que nenhum arco atinge a capacidade;
3. usa a folga de dualidade ``grad^T (f - y)`` como critério de parada. Ela limita
   superiormente ``Phi(f) - Phi*``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from modelo import dphi, phi
from rede import Rede, tudo_ou_nada


@dataclass
class ResultadoPNL:
    metodo: str
    status: str
    X: np.ndarray
    f: np.ndarray
    objetivo: float
    limite_inferior: float
    gap_rel: float
    iteracoes: int
    tempo_cpu: float
    historico: dict = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


def busca_linear(f: np.ndarray, d: np.ndarray, c: np.ndarray, tol: float = 1e-12) -> float:
    """Minimiza ``h(l) = Phi(f + l d)`` em ``[0, min(1, l_cap))``.

    ``h`` é convexa, então basta achar a raiz de ``h'``. Usa Newton com salvaguarda
    por bisseção.
    """
    sobe = d > 0
    l_cap = np.min((c[sobe] - f[sobe]) / d[sobe]) if sobe.any() else np.inf

    def derivadas(l: float) -> tuple[float, float]:
        r = c - f - l * d
        return float(np.sum(c * d / r**2)), float(np.sum(2.0 * c * d * d / r**3))

    h0, _ = derivadas(0.0)
    if h0 >= 0.0:
        return 0.0
    if l_cap > 1.0:
        h1, _ = derivadas(1.0)
        if h1 <= 0.0:
            return 1.0
        lo, hi = 0.0, 1.0
    else:
        lo, hi = 0.0, float(l_cap)  # h' -> +inf quando l -> l_cap
    l = 0.5 * (lo + hi)
    for _ in range(100):
        h1, h2 = derivadas(l)
        if abs(h1) <= tol * abs(h0):
            break
        if h1 > 0:
            hi = l
        else:
            lo = l
        if hi - lo <= 1e-15 * max(1.0, hi):
            break
        novo = l - h1 / h2 if h2 > 0 else np.nan
        l = novo if (np.isfinite(novo) and lo < novo < hi) else 0.5 * (lo + hi)
    return float(l)


def frank_wolfe(
    rede: Rede,
    X0: np.ndarray,
    tol: float = 1e-4,
    max_iter: int = 20000,
    tempo_max: float | None = None,
) -> ResultadoPNL:
    """Roda Frank-Wolfe a partir de ``X0`` (|T|, m) até ``folga / Phi <= tol``."""
    c = rede.cap
    X = X0.copy()
    f = X.sum(axis=0)
    hist = {"iteracao": [], "tempo_cpu": [], "objetivo": [], "folga": [], "limite_inferior": []}
    melhor_li = -np.inf
    status = "max_iter"
    t0 = time.process_time()
    k = 0
    while True:
        valor = phi(f, c)
        g = dphi(f, c)
        Y = tudo_ou_nada(rede, g)
        y = Y.sum(axis=0)
        folga = float(g @ (f - y))
        melhor_li = max(melhor_li, valor - folga)
        agora = time.process_time() - t0
        hist["iteracao"].append(k)
        hist["tempo_cpu"].append(agora)
        hist["objetivo"].append(valor)
        hist["folga"].append(folga)
        hist["limite_inferior"].append(melhor_li)
        if folga <= tol * valor:
            status = "convergiu"
            break
        if k >= max_iter:
            break
        if tempo_max is not None and agora >= tempo_max:
            status = "tempo_max"
            break
        passo = busca_linear(f, y - f, c)
        if passo <= 0.0:
            status = "passo_nulo"
            break
        X += passo * (Y - X)
        f = X.sum(axis=0)
        k += 1
    tempo = time.process_time() - t0
    valor = phi(f, c)
    return ResultadoPNL(
        metodo="Frank-Wolfe",
        status=status,
        X=X,
        f=f,
        objetivo=valor,
        limite_inferior=melhor_li,
        gap_rel=hist["folga"][-1] / valor,
        iteracoes=k,
        tempo_cpu=tempo,
        historico={chave: np.asarray(v) for chave, v in hist.items()},
    )
