"""SUMT (Sequential Unconstrained Minimization Technique) com barreira logarítmica.

Segue Fiacco e McCormick: a restrição ``x >= 0`` entra no objetivo por uma barreira,

    B(x; mu) = Phi(f(x)) - mu * sum ln(x),

e resolve-se uma sequência de subproblemas com ``mu`` decrescente, cada um partindo
da solução do anterior. A restrição ``f < c`` já é uma barreira natural de ``Phi``.

As igualdades de conservação são lineares e ficam fora da barreira: cada subproblema
é minimizado pelo método de Newton restrito ao subespaço afim ``N_t x^t = d^t``, o
que equivale a um Newton irrestrito nas coordenadas do espaço nulo.

Sistema de Newton. Com ``D_t = diag(mu / x_t^2)``, ``W = diag(Phi''(f))`` e a variável
auxiliar ``eta = W df + Phi'(f)``, as condições são

    D_t dx_t + N_t^T lam_t + eta = a_t      (a_t = mu / x_t)
    W df - eta                   = b        (b = -Phi'(f))
    N_t dx_t                     = r_t      (r_t = d^t - N_t x^t, ~0)
    sum_t dx_t - df              = e        (e = 0)

Eliminando por destino aparecem Laplacianos ponderados ``L_t = N_t D_t^-1 N_t^T``
(um por destino, de ordem n) e resta um sistema denso simétrico definido positivo de
ordem m:

    (W^-1 + sum_t P_t) eta = sum_t P_t a_t + sum_t Z_t^T r_t - W^-1 b - e,
    P_t = D_t^-1 - D_t^-1 N_t^T L_t^-1 N_t D_t^-1,   Z_t = L_t^-1 N_t D_t^-1.

Essa eliminação custa O(|T| n^3 + |T| n m^2 + m^3) por iteração, mas perde precisão
quando ``mu`` é pequeno (``D_t^-1 = x^2/mu`` enorme gera cancelamento). Por isso a
solução é corrigida por refinamento iterativo: o resíduo do sistema completo é
avaliado diretamente e a eliminação é reaplicada como solver aproximado.

No centro exato de cada subproblema vale ``Phi(x(mu)) - Phi* <= mu * n_x``, com
``n_x`` o número de variáveis; essa cota é o critério de parada externo. Os
multiplicadores ``-lam_t`` são potenciais nodais que dão um limite inferior dual.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

from frank_wolfe import ResultadoPNL
from modelo import limite_dual, matriz_agregacao, matriz_conservacao, phi
from rede import Rede


def _barreira(X: np.ndarray, f: np.ndarray, c: np.ndarray, mu: float) -> float:
    return float(np.sum(f / (c - f)) - mu * np.sum(np.log(X)))


class SistemaNewton:
    """Fatoração estruturada do sistema de Newton em ``(X, f, mu)``."""

    def __init__(self, rede: Rede, X: np.ndarray, f: np.ndarray, mu: float):
        c, N = rede.cap, rede.N
        nT, n, m = rede.nT, rede.n, rede.m
        self.rede, self.X, self.mu = rede, X, mu
        self.k = np.arange(nT)
        self.t = rede.destinos
        self.p = c / (c - f) ** 2
        self.w = 2.0 * c / (c - f) ** 3
        self.Dinv = X * X / mu

        M = N[None, :, :] * self.Dinv[:, None, :]  # (T, n, m): N D_t^-1
        L = M @ N.T  # (T, n, n): Laplacianos ponderados
        M[self.k, self.t, :] = 0.0  # o destino é o nó de referência
        L[self.k, self.t, :] = 0.0
        L[self.k, :, self.t] = 0.0
        L[self.k, self.t, self.t] = 1.0
        self.M = M
        self.Linv = np.linalg.inv(L)
        self.Z = self.Linv @ M  # (T, n, m)

        S = -(M.reshape(nT * n, m).T @ self.Z.reshape(nT * n, m))
        S[np.diag_indices(m)] += self.Dinv.sum(axis=0) + 1.0 / self.w
        self.chol = cho_factor(S, lower=True, check_finite=False)

    def _Nt(self, lam: np.ndarray) -> np.ndarray:
        """``N_t^T lam_t`` para todos os destinos: diferença de potencial por arco."""
        return lam[:, self.rede.cauda] - lam[:, self.rede.cabeca]

    def _eliminar(self, a, b, r, e):
        MA = np.einsum("tna,ta->tn", self.M, a)
        Pa = self.Dinv * a - np.einsum("tna,tn->ta", self.M, np.einsum("tij,tj->ti", self.Linv, MA))
        Zr = np.einsum("tna,tn->ta", self.Z, r)
        rhs = Pa.sum(axis=0) + Zr.sum(axis=0) - b / self.w - e
        eta = cho_solve(self.chol, rhs, check_finite=False)
        V = a - eta[None, :]
        lam = np.einsum("tij,tj->ti", self.Linv, np.einsum("tna,ta->tn", self.M, V) - r)
        lam[self.k, self.t] = 0.0
        dX = self.Dinv * (V - self._Nt(lam))
        df = (eta + b) / self.w
        return dX, df, lam, eta

    def _residuo(self, sol, a, b, r, e):
        dX, df, lam, eta = sol
        N = self.rede.N
        r1 = a - (self.mu * dX / (self.X * self.X) + self._Nt(lam) + eta[None, :])
        r2 = b - (self.w * df - eta)
        r3 = r - dX @ N.T
        r3[self.k, self.t] = 0.0
        r4 = e - (dX.sum(axis=0) - df)
        return r1, r2, r3, r4

    def resolver(self, a, b, r, e, max_refino: int = 6):
        """Resolve o sistema com refinamento iterativo. Devolve também o nº de rodadas."""
        sol = self._eliminar(a, b, r, e)
        melhor = np.inf
        rodadas = 0
        for rodadas in range(1, max_refino + 1):
            res = self._residuo(sol, a, b, r, e)
            # resíduo em escala comparável: o bloco dual é multiplicado por x
            norma = max(
                float(np.abs(self.X * res[0]).max()) / self.mu,
                float(np.abs(res[1] / self.p).max()),
                float(np.abs(res[2]).max()),
                float(np.abs(res[3]).max()),
            )
            if norma <= 1e-13 or norma >= 0.5 * melhor:
                break
            melhor = norma
            corr = self._eliminar(*res)
            sol = tuple(s + d for s, d in zip(sol, corr))
        # Reprojeção: garante N_t dx_t = r_t na precisão da máquina, para que erros
        # de arredondamento da eliminação não se acumulem como inviabilidade.
        dX, df, lam, eta = sol
        N = self.rede.N
        for _ in range(4):
            erro = dX @ N.T - r
            erro[self.k, self.t] = 0.0
            if np.abs(erro).max() <= 1e-15:
                break
            dX = dX - np.einsum("tna,tn->ta", self.Z, erro)
        return (dX, dX.sum(axis=0) - e, lam, eta), rodadas


class SistemaKKT:
    """Mesmo sistema de Newton, resolvido por LU esparsa do sistema KKT completo.

    Usa a variável escalada ``dxi = dx / x``, que deixa o bloco da barreira igual a
    ``mu I`` e evita o cancelamento da eliminação estruturada. É bem mais lento (a
    fatoração genérica não aproveita a estrutura por destino), mas preciso para
    ``mu`` muito pequeno. Serve de referência.
    """

    def __init__(self, rede: Rede, X: np.ndarray, f: np.ndarray, mu: float):
        c = rede.cap
        nT, n, m = rede.nT, rede.n, rede.m
        self.rede, self.X, self.mu = rede, X, mu
        self.k = np.arange(nT)
        self.t = rede.destinos
        self.p = c / (c - f) ** 2
        self.w = 2.0 * c / (c - f) ** 3
        if "kkt" not in rede._cache:  # blocos que não mudam entre iterações
            cons, _ = matriz_conservacao(rede)
            E = matriz_agregacao(rede)
            ik = np.repeat(np.arange(nT), n - 1)
            iv = np.concatenate([np.flatnonzero(np.arange(n) != t) for t in rede.destinos])
            rede._cache["kkt"] = (cons.T.tocsr(), E.T.tocsr(), ik, iv)
        consT, ET, self.ik, self.iv = rede._cache["kkt"]
        nx = nT * m
        Dx = sp.diags(X.ravel())
        XN, XE = Dx @ consT, Dx @ ET
        Im = sp.identity(m, format="csr")
        self.K = sp.bmat(
            [
                [mu * sp.identity(nx), None, XN, XE],
                [None, sp.diags(self.w), None, -Im],
                [XN.T, None, None, None],
                [XE.T, -Im, None, None],
            ],
            format="csc",
        )
        self.lu = splu(self.K)

    def resolver(self, a, b, r, e, max_refino: int = 2):
        nT, n, m = self.rede.nT, self.rede.n, self.rede.m
        nx = nT * m
        rhs = np.concatenate([(self.X * a).ravel(), b, r[self.ik, self.iv], e])
        sol = self.lu.solve(rhs)
        for _ in range(max_refino):
            sol += self.lu.solve(rhs - self.K @ sol)
        dX = sol[:nx].reshape(nT, m) * self.X
        lam = np.zeros((nT, n))
        lam[self.ik, self.iv] = sol[nx + m : nx + m + self.ik.size]
        return (dX, sol[nx : nx + m], lam, sol[nx + m + self.ik.size :]), max_refino


def sumt(
    rede: Rede,
    X0: np.ndarray,
    tol: float = 1e-8,
    teta: float = 0.1,
    mu0: float | None = None,
    tol_centro: float = 1e-3,
    max_newton: int = 2000,
    alfa: float = 0.01,
    beta: float = 0.5,
    solver: str = "estruturado",
    max_internas: int = 60,
) -> ResultadoPNL:
    """Barreira a partir de ``X0`` estritamente viável até ``mu n_x <= tol * Phi``.

    ``solver`` escolhe a álgebra linear do passo de Newton: ``"estruturado"``
    (eliminação por destino, rápida) ou ``"kkt"`` (LU esparsa, referência). Se um
    subproblema não centraliza em ``max_internas`` passos ou a busca linear deixa de
    reduzir a barreira, o método para com status ``"limite_numerico"``.
    """
    Sistema = {"estruturado": SistemaNewton, "kkt": SistemaKKT}[solver]
    c = rede.cap
    X = X0.copy()
    f = X.sum(axis=0)
    if X.min() <= 0 or (c - f).min() <= 0:
        raise ValueError("o ponto inicial precisa ser estritamente viável")
    nx = X.size
    mu = phi(f, c) / nx if mu0 is None else mu0
    hist = {"iteracao": [], "tempo_cpu": [], "objetivo": [], "mu": [], "cota": [], "decremento": []}
    status = "max_iter"
    externas = 0
    refinos = 0
    it = 0
    lam = None
    t0 = time.process_time()

    def registrar(dec: float) -> None:
        hist["iteracao"].append(it)
        hist["tempo_cpu"].append(time.process_time() - t0)
        hist["objetivo"].append(phi(f, c))
        hist["mu"].append(mu)
        hist["cota"].append(mu * nx)
        hist["decremento"].append(dec)

    registrar(np.nan)
    zero_m = np.zeros(rede.m)
    travou = False
    while it < max_newton and not travou:
        # minimização do subproblema B(x; mu) por Newton amortecido
        internas = 0
        while it < max_newton:
            sistema = Sistema(rede, X, f, mu)
            R = rede.Dt - X @ rede.N.T
            R[sistema.k, sistema.t] = 0.0
            (dX, df, lam, _), rod = sistema.resolver(mu / X, -sistema.p, R, zero_m)
            refinos += rod
            # decremento de Newton lambda^2 = dx^T H dx (soma de termos não negativos)
            dec = mu * float(np.sum((dX / X) ** 2)) + float(np.sum(sistema.w * df * df))
            if dec / 2.0 <= tol_centro * mu * nx:
                break
            desce = dX < 0
            passo = 1.0
            if desce.any():
                passo = min(passo, 0.995 * float(np.min(-X[desce] / dX[desce])))
            sobe = df > 0
            if sobe.any():
                passo = min(passo, 0.995 * float(np.min((c[sobe] - f[sobe]) / df[sobe])))
            b0 = _barreira(X, f, c, mu)
            inclinacao = float(np.sum((sistema.p[None, :] - mu / X) * dX))
            while True:
                Xn = X + passo * dX
                fn = Xn.sum(axis=0)
                if _barreira(Xn, fn, c, mu) <= b0 + alfa * passo * inclinacao:
                    break
                passo *= beta
                if passo < 1e-10:
                    travou = True
                    break
            internas += 1
            if travou or internas > max_internas:
                travou = True
                break
            X, f = Xn, fn
            it += 1
            registrar(dec)
        externas += 1
        if travou:
            status = "limite_numerico"
            break
        if mu * nx <= tol * phi(f, c):
            status = "convergiu"
            break
        mu *= teta
    tempo = time.process_time() - t0
    valor = phi(f, c)
    potenciais = -lam
    return ResultadoPNL(
        metodo="SUMT",
        status=status,
        X=X,
        f=f,
        objetivo=valor,
        limite_inferior=limite_dual(rede, potenciais),
        gap_rel=mu * nx / valor,
        iteracoes=it,
        tempo_cpu=tempo,
        historico={chave: np.asarray(v) for chave, v in hist.items()},
        extras={
            "iteracoes_externas": externas,
            "mu_final": mu,
            "rodadas_refino": refinos,
            "potenciais": potenciais,
            "solver": solver,
        },
    )
