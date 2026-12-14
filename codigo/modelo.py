"""Modelos de otimização do problema de roteamento.

PNL (atraso de Kleinrock):
    min  Phi(f) = sum_a f_a / (c_a - f_a)
    s.a. N_t x^t = d^t  para todo destino t,   f = sum_t x^t,   x >= 0,   f < c.

PL1 (mínima utilização máxima):
    min  alfa   s.a. conservação,  sum_t x^t_a <= alfa * c_a,  x >= 0.

PL2 (aproximação linear por partes de Phi, por tangentes):
    min  sum_a z_a
    s.a. conservação,  f = sum_t x^t,
         z_a >= f_a / (c_a (1-u_j)^2) - u_j^2 / (1-u_j)^2   para cada tangente j,
         f_a <= u_max * c_a,  x, f, z >= 0.

``Phi`` é o número médio de pacotes no sistema (soma de filas M/M/1); o atraso
médio por pacote é ``Phi`` dividido pela taxa total de chegada de pacotes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from rede import Rede, tudo_ou_nada

# ---------------------------------------------------------------- função de Kleinrock


def phi(f: np.ndarray, c: np.ndarray) -> float:
    return float(np.sum(f / (c - f)))


def dphi(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    return c / (c - f) ** 2


def d2phi(f: np.ndarray, c: np.ndarray) -> np.ndarray:
    return 2.0 * c / (c - f) ** 3


def certificado(rede: Rede, f: np.ndarray) -> tuple[float, float]:
    """Folga de dualidade de Frank-Wolfe em ``f`` e o limite inferior que ela implica.

    Pela convexidade, ``Phi* >= Phi(f) + grad(f)^T (y - f)`` para todo fluxo viável
    ``y``; o mínimo do lado direito é atingido pelo roteamento de caminhos mínimos.
    Vale para qualquer ``f`` viável, venha de qual algoritmo vier.
    """
    g = dphi(f, rede.cap)
    y = tudo_ou_nada(rede, g).sum(axis=0)
    folga = float(g @ (f - y))
    return folga, phi(f, rede.cap) - folga


def limite_dual(rede: Rede, potenciais: np.ndarray) -> float:
    """Limite inferior de ``Phi*`` dado por potenciais nodais ``nu`` (|T|, n).

    Dualizando a conservação com multiplicadores ``nu_t`` (``nu_t[t] = 0``), o
    Lagrangiano se separa por arco e seu ínfimo é

        q(nu) = sum_t nu_t^T d^t - sum_a phi_a*(s_a),   s_a = max_t (nu_t[cauda] - nu_t[cabeça]),

    com a conjugada ``phi_a*(s) = (sqrt(c_a s) - 1)^2`` se ``s > 1/c_a`` e 0 caso
    contrário. Por dualidade fraca, ``q(nu) <= Phi*`` para qualquer ``nu``.
    """
    dif = potenciais[:, rede.cauda] - potenciais[:, rede.cabeca]
    s = dif.max(axis=0) * rede.cap
    conj = np.where(s > 1.0, (np.sqrt(np.maximum(s, 0.0)) - 1.0) ** 2, 0.0)
    nu_d = potenciais * rede.Dt
    nu_d[np.arange(rede.nT), rede.destinos] = 0.0
    return float(nu_d.sum() - conj.sum())


# ---------------------------------------------------------------- blocos lineares


def matriz_conservacao(rede: Rede) -> tuple[sp.csr_matrix, np.ndarray]:
    """Restrições ``N_t x^t = d^t`` empilhadas por destino (linha do destino removida)."""
    n, m, nT = rede.n, rede.m, rede.nT
    arcos = np.arange(m)
    linhas, colunas, valores, rhs = [], [], [], []
    base = 0
    for k, t in enumerate(rede.destinos):
        nova = -np.ones(n, dtype=np.int64)
        fica = np.flatnonzero(np.arange(n) != t)
        nova[fica] = base + np.arange(n - 1)
        for no, coef in ((rede.cauda, 1.0), (rede.cabeca, -1.0)):
            ok = no != t
            linhas.append(nova[no[ok]])
            colunas.append(k * m + arcos[ok])
            valores.append(np.full(ok.sum(), coef))
        rhs.append(rede.Dt[k, fica])
        base += n - 1
    A = sp.csr_matrix(
        (np.concatenate(valores), (np.concatenate(linhas), np.concatenate(colunas))),
        shape=(base, nT * m),
    )
    return A, np.concatenate(rhs)


def matriz_agregacao(rede: Rede) -> sp.csr_matrix:
    """``E`` (m, |T| m) tal que ``f = E x``."""
    m, nT = rede.m, rede.nT
    return sp.hstack([sp.identity(m, format="csr")] * nT, format="csr")


@dataclass
class ProblemaPL:
    nome: str
    c: np.ndarray
    A_ub: sp.csr_matrix
    b_ub: np.ndarray
    A_eq: sp.csr_matrix
    b_eq: np.ndarray

    @property
    def linhas(self) -> int:
        return self.A_ub.shape[0] + self.A_eq.shape[0]

    @property
    def colunas(self) -> int:
        return self.c.size


def pl_mlu(rede: Rede) -> ProblemaPL:
    """PL1: variáveis ``[x (|T| m), alfa]``."""
    m, nT = rede.m, rede.nT
    cons, d = matriz_conservacao(rede)
    A_eq = sp.hstack([cons, sp.csr_matrix((cons.shape[0], 1))], format="csr")
    A_ub = sp.hstack([matriz_agregacao(rede), -sp.csr_matrix(rede.cap.reshape(-1, 1))], format="csr")
    c = np.zeros(nT * m + 1)
    c[-1] = 1.0
    return ProblemaPL("PL1", c, A_ub, np.zeros(m), A_eq, d)


def pontos_tangencia(K: int, u_max: float) -> np.ndarray:
    """K utilizações em [0, u_max], com (1 - u) em progressão geométrica."""
    return 1.0 - (1.0 - u_max) ** (np.arange(K) / (K - 1))


def pl_tangentes(rede: Rede, K: int, u_max: float = 0.99) -> ProblemaPL:
    """PL2: variáveis ``[x (|T| m), f (m), z (m)]``.

    Cada tangente é escrita multiplicada por ``(1-u_j)^2``:
    ``f_a / c_a - (1-u_j)^2 z_a <= u_j^2``, o que mantém os coeficientes em [0, 1/c_a].
    """
    m, nT = rede.m, rede.nT
    u = pontos_tangencia(K, u_max)
    cons, d = matriz_conservacao(rede)
    zero = sp.csr_matrix((cons.shape[0], 2 * m))
    Im = sp.identity(m, format="csr")
    acopla = sp.hstack([matriz_agregacao(rede), -Im, sp.csr_matrix((m, m))], format="csr")
    A_eq = sp.vstack([sp.hstack([cons, zero], format="csr"), acopla], format="csr")
    b_eq = np.concatenate([d, np.zeros(m)])

    inv_c = sp.diags(1.0 / rede.cap, format="csr")
    blocos, rhs = [], []
    for uj in u:
        blocos.append(sp.hstack([sp.csr_matrix((m, nT * m)), inv_c, -((1 - uj) ** 2) * Im], format="csr"))
        rhs.append(np.full(m, uj**2))
    blocos.append(sp.hstack([sp.csr_matrix((m, nT * m)), Im, sp.csr_matrix((m, m))], format="csr"))
    rhs.append(u_max * rede.cap)
    A_ub = sp.vstack(blocos, format="csr")
    b_ub = np.concatenate(rhs)

    c = np.zeros(nT * m + 2 * m)
    c[-m:] = 1.0
    return ProblemaPL(f"PL2(K={K})", c, A_ub, b_ub, A_eq, b_eq)


def extrair_fluxos(rede: Rede, x: np.ndarray) -> np.ndarray:
    """Primeiras ``|T| m`` variáveis de uma solução de PL1/PL2 como matriz (|T|, m)."""
    return np.asarray(x[: rede.nT * rede.m]).reshape(rede.nT, rede.m)


def ponto_interior(rede: Rede, X: np.ndarray, fracao: float = 0.5) -> np.ndarray:
    """Desloca ``X`` para o interior estrito (x > 0) sem violar a conservação.

    Soma a mesma constante a todos os arcos de cada destino. Como todo enlace tem os
    dois sentidos, isso equivale a somar circulações e mantém ``N_t x^t = d^t``. A
    constante consome ``fracao`` da menor folga de capacidade.
    """
    f = X.sum(axis=0)
    folga = float((rede.cap - f).min())
    if folga <= 0:
        raise ValueError("ponto de partida sem folga de capacidade")
    return np.maximum(X, 0.0) + fracao * folga / rede.nT
