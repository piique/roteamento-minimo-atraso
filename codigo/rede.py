"""Leitura das instâncias SNDlib e estruturas básicas do problema de roteamento.

Convenções usadas em todo o código:

* cada enlace não direcionado da SNDlib vira dois arcos direcionados, cada um com a
  capacidade total do enlace;
* a capacidade de um enlace é a capacidade pré-instalada, quando ela é positiva, ou
  a capacidade do primeiro módulo listado, caso contrário;
* cada demanda listada é tratada como um fluxo direcionado origem -> destino;
* capacidades e demandas são divididas pela maior capacidade da rede, de modo que as
  capacidades ficam em (0, 1]. A função de Kleinrock não muda com essa escala;
* os fluxos são agregados por destino: ``X[k, a]`` é o fluxo no arco ``a`` com destino
  ``destinos[k]``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

_SECAO = re.compile(r"^(NODES|LINKS|DEMANDS|ADMISSIBLE_PATHS|META)\s*\(\s*$")
_ENLACE = re.compile(
    r"^\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s*\(([^)]*)\)"
)
_DEMANDA = re.compile(r"^\s*(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s*(\S+)\s+(\S+)\s+(\S+)")
_NO = re.compile(r"^\s*(\S+)\s*\(")


@dataclass
class Rede:
    """Rede direcionada com capacidades e matriz de demandas."""

    nome: str
    nos: list[str]
    cauda: np.ndarray  # (m,) nó de origem de cada arco
    cabeca: np.ndarray  # (m,) nó de destino de cada arco
    cap: np.ndarray  # (m,) capacidade normalizada
    D: np.ndarray  # (n, n) demanda normalizada, D[s, t]
    escala: float = 1.0  # fator pelo qual os dados originais foram divididos
    carga: float | None = None  # utilização máxima mínima (alvo de calibração)
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def n(self) -> int:
        return len(self.nos)

    @property
    def m(self) -> int:
        return len(self.cap)

    @property
    def destinos(self) -> np.ndarray:
        """Nós que recebem alguma demanda."""
        if "destinos" not in self._cache:
            self._cache["destinos"] = np.flatnonzero(self.D.sum(axis=0) > 0)
        return self._cache["destinos"]

    @property
    def nT(self) -> int:
        return len(self.destinos)

    @property
    def Dt(self) -> np.ndarray:
        """(|T|, n): ``Dt[k, v]`` é a demanda de ``v`` para ``destinos[k]``."""
        if "Dt" not in self._cache:
            self._cache["Dt"] = np.ascontiguousarray(self.D[:, self.destinos].T)
        return self._cache["Dt"]

    @property
    def gama(self) -> float:
        """Tráfego total oferecido à rede."""
        return float(self.D.sum())

    @property
    def N(self) -> np.ndarray:
        """Matriz de incidência nó-arco densa (n, m): +1 na cauda, -1 na cabeça."""
        if "N" not in self._cache:
            N = np.zeros((self.n, self.m))
            N[self.cauda, np.arange(self.m)] = 1.0
            N[self.cabeca, np.arange(self.m)] = -1.0
            self._cache["N"] = N
        return self._cache["N"]

    @property
    def arco_de(self) -> np.ndarray:
        """(n, n): índice do arco (v, w) ou -1 se ele não existe."""
        if "arco_de" not in self._cache:
            tab = -np.ones((self.n, self.n), dtype=np.int64)
            tab[self.cauda, self.cabeca] = np.arange(self.m)
            self._cache["arco_de"] = tab
        return self._cache["arco_de"]

    def com_demanda_escalada(self, fator: float, carga: float | None = None) -> "Rede":
        """Cópia da rede com todas as demandas multiplicadas por ``fator``."""
        return replace(self, D=self.D * fator, carga=carga, _cache={})

    def residuo_conservacao(self, X: np.ndarray) -> float:
        """Maior violação absoluta de ``N x^t = d^t`` (linha do próprio destino excluída)."""
        R = X @ self.N.T - self.Dt  # (|T|, n)
        R[np.arange(self.nT), self.destinos] = 0.0
        return float(np.abs(R).max())


def ler_sndlib(caminho: str | Path) -> Rede:
    """Lê um arquivo no formato nativo da SNDlib e devolve a rede normalizada."""
    caminho = Path(caminho)
    secao = None
    nos: list[str] = []
    enlaces: list[tuple[str, str, float]] = []
    demandas: list[tuple[str, str, float]] = []
    for linha in caminho.read_text(encoding="utf-8", errors="replace").splitlines():
        s = linha.strip()
        if not s or s.startswith("#") or s.startswith("?"):
            continue
        achou = _SECAO.match(s)
        if achou:
            secao = achou.group(1)
            continue
        if s == ")":
            secao = None
            continue
        if secao == "NODES":
            nos.append(_NO.match(linha).group(1))
        elif secao == "LINKS":
            g = _ENLACE.match(linha)
            pre = float(g.group(4))
            modulos = [float(v) for v in g.group(8).split()][0::2]
            capacidade = pre if pre > 0 else modulos[0]
            enlaces.append((g.group(2), g.group(3), capacidade))
        elif secao == "DEMANDS":
            g = _DEMANDA.match(linha)
            demandas.append((g.group(2), g.group(3), float(g.group(5))))

    idx = {nome: i for i, nome in enumerate(nos)}
    n = len(nos)
    cauda, cabeca, cap = [], [], []
    vistos = set()
    for a, b, c in enlaces:
        for u, v in ((idx[a], idx[b]), (idx[b], idx[a])):
            if (u, v) in vistos:
                raise ValueError(f"arco paralelo {nos[u]} -> {nos[v]} em {caminho.name}")
            vistos.add((u, v))
            cauda.append(u)
            cabeca.append(v)
            cap.append(c)
    D = np.zeros((n, n))
    for a, b, valor in demandas:
        D[idx[a], idx[b]] += valor
    np.fill_diagonal(D, 0.0)

    cap = np.asarray(cap, dtype=float)
    escala = float(cap.max())
    rede = Rede(
        nome=caminho.stem,
        nos=nos,
        cauda=np.asarray(cauda, dtype=np.int64),
        cabeca=np.asarray(cabeca, dtype=np.int64),
        cap=cap / escala,
        D=D / escala,
        escala=escala,
    )
    _verificar_conexa(rede)
    return rede


def _verificar_conexa(rede: Rede) -> None:
    grafo = csr_matrix((np.ones(rede.m), (rede.cauda, rede.cabeca)), shape=(rede.n, rede.n))
    dist = dijkstra(grafo, directed=True, indices=0)
    if not np.all(np.isfinite(dist)):
        raise ValueError(f"rede {rede.nome} não é conexa")


def tudo_ou_nada(rede: Rede, custo: np.ndarray) -> np.ndarray:
    """Roteia toda a demanda pelos caminhos mínimos segundo ``custo`` (por arco, > 0).

    Devolve ``Y`` (|T|, m), o vértice do politopo de fluxos que minimiza
    ``sum_a custo[a] * f_a``. É a solução do subproblema linear do Frank-Wolfe.
    """
    n, m, nT = rede.n, rede.m, rede.nT
    # grafo invertido: caminhos mínimos a partir de t no invertido = caminhos até t
    invertido = csr_matrix((custo, (rede.cabeca, rede.cauda)), shape=(n, n))
    dist, pred = dijkstra(invertido, directed=True, indices=rede.destinos, return_predecessors=True)
    ordem = np.argsort(-dist, axis=1, kind="stable")  # nós mais distantes primeiro
    acumulado = rede.Dt.copy()
    Y = np.zeros((nT, m))
    linhas = np.arange(nT)
    arco_de = rede.arco_de
    for k in range(n):
        v = ordem[:, k]
        prox = pred[linhas, v]  # próximo salto de v rumo ao destino
        ok = prox >= 0
        r, vv, pp = linhas[ok], v[ok], prox[ok]
        q = acumulado[r, vv]
        acumulado[r, pp] += q
        Y[r, arco_de[vv, pp]] = q
    return Y
