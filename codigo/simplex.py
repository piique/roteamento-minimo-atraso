"""Método Simplex revisado em duas fases (implementação própria).

Resolve ``min c^T x  s.a.  A_ub x <= b_ub,  A_eq x = b_eq,  x >= 0``.

Detalhes de implementação:

* forma padrão com variáveis de folga e, onde não há folga básica viável, variáveis
  artificiais (Fase 1 minimiza a soma das artificiais);
* a base é mantida fatorada: LU esparsa (SuperLU, via SciPy) refeita a cada
  ``refatorar`` pivôs, com atualizações na forma produto da inversa (vetores eta)
  entre duas refatorações;
* entrada na base pela regra de Dantzig (custo reduzido mais negativo). Depois de
  ``limite_estagnacao`` pivôs seguidos sem progresso (objetivo parado e nenhuma
  artificial expulsa), troca para a regra de Bland (menor índice), que garante
  terminação finita, e volta para Dantzig assim que há progresso;
* teste da razão de Harris (duas passagens, escolhe o maior pivô entre os quase
  empatados) no modo Dantzig e teste exato com menor índice no modo Bland;
* contra a degenerescência, o lado direito é perturbado por valores pequenos e
  distintos (``b_i + delta * (1 + frac(i * phi))``, determinístico). A solução
  devolvida é a da base final com o lado direito original.

A única rotina numérica externa é a fatoração LU esparsa; a lógica do Simplex
(precificação, teste da razão, troca de base, fases) está toda neste arquivo.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu


@dataclass
class ResultadoSimplex:
    status: str  # "otimo", "inviavel", "ilimitado", "limite_iteracoes" ou "base_singular"
    x: np.ndarray | None
    objetivo: float
    iteracoes: int
    iteracoes_fase1: int
    pivos_degenerados: int
    iteracoes_bland: int
    refatoracoes: int
    tempo_cpu: float
    duais: np.ndarray | None = None
    inviabilidade: float = 0.0
    perturbacao: float = 0.0  # nível de perturbação da tentativa aceita


class _Base:
    """Base fatorada: LU esparsa mais arquivo de vetores eta."""

    def __init__(self, A: sp.csc_matrix, colunas: np.ndarray):
        self.A = A
        self.refatoracoes = 0
        self.refatorar(colunas)

    def refatorar(self, colunas: np.ndarray) -> None:
        self.lu = splu(self.A[:, colunas].tocsc())
        self.etas: list[tuple[int, float, np.ndarray, np.ndarray]] = []
        self.refatoracoes += 1

    def ftran(self, v: np.ndarray) -> np.ndarray:
        """Resolve ``B d = v``."""
        d = self.lu.solve(v)
        for p, piv, idx, val in self.etas:
            dp = d[p] / piv
            if dp != 0.0:
                d[idx] -= val * dp
            d[p] = dp
        return d

    def btran(self, v: np.ndarray) -> np.ndarray:
        """Resolve ``B^T y = v``."""
        w = v.copy()
        for p, piv, idx, val in reversed(self.etas):
            w[p] = (w[p] - val @ w[idx]) / piv
        return self.lu.solve(w, trans="T")

    def atualizar(self, p: int, d: np.ndarray) -> None:
        """Registra a troca da coluna básica da posição ``p`` (``d`` = B^-1 a_q)."""
        idx = np.flatnonzero(d)
        idx = idx[idx != p]
        self.etas.append((p, float(d[p]), idx, d[idx].copy()))


def simplex(
    c,
    A_ub=None,
    b_ub=None,
    A_eq=None,
    b_eq=None,
    tol: float = 1e-9,
    tol_pivo: float = 1e-9,
    refatorar: int = 64,
    limite_estagnacao: int | None = None,
    max_iter: int | None = None,
    perturbacao: float = 1e-6,
) -> ResultadoSimplex:
    t0 = time.process_time()
    c = np.asarray(c, dtype=float)
    n = c.size
    blocos, lados, eh_ub = [], [], []
    if A_ub is not None and A_ub.shape[0] > 0:
        blocos.append(sp.csr_matrix(A_ub))
        lados.append(np.asarray(b_ub, dtype=float))
        eh_ub.append(np.ones(A_ub.shape[0], dtype=bool))
    if A_eq is not None and A_eq.shape[0] > 0:
        blocos.append(sp.csr_matrix(A_eq))
        lados.append(np.asarray(b_eq, dtype=float))
        eh_ub.append(np.zeros(A_eq.shape[0], dtype=bool))
    A0 = sp.vstack(blocos, format="csr")
    b = np.concatenate(lados)
    eh_ub = np.concatenate(eh_ub)
    m = A0.shape[0]

    # lado direito não negativo
    sinal = np.where(b < 0, -1.0, 1.0)
    A0 = sp.diags(sinal) @ A0
    b = b * sinal

    # folgas (uma por linha de desigualdade; coeficiente -1 se a linha foi invertida)
    linhas_ub = np.flatnonzero(eh_ub)
    folgas = sp.csr_matrix(
        (sinal[linhas_ub], (linhas_ub, np.arange(linhas_ub.size))), shape=(m, linhas_ub.size)
    )
    # artificiais onde a folga não serve de variável básica inicial
    precisa_art = ~(eh_ub & (sinal > 0))
    linhas_art = np.flatnonzero(precisa_art)
    artificiais = sp.csr_matrix(
        (np.ones(linhas_art.size), (linhas_art, np.arange(linhas_art.size))),
        shape=(m, linhas_art.size),
    )
    A = sp.hstack([A0, folgas, artificiais], format="csc")
    AT = A.T.tocsr()
    n_tot = A.shape[1]
    primeira_art = n + linhas_ub.size
    eh_art = np.zeros(n_tot, dtype=bool)
    eh_art[primeira_art:] = True

    pos_folga = np.full(m, -1, dtype=np.int64)
    pos_folga[linhas_ub] = n + np.arange(linhas_ub.size)
    pos_art = np.full(m, -1, dtype=np.int64)
    pos_art[linhas_art] = primeira_art + np.arange(linhas_art.size)
    base_inicial = np.where(precisa_art, pos_art, pos_folga)

    if limite_estagnacao is None:
        limite_estagnacao = max(500, m)
    if max_iter is None:
        max_iter = 200 * (m + n_tot)

    escala_b = max(1.0, float(np.abs(b).max())) if m else 1.0
    # perturbação determinística (sequência de Weyl), diferente em cada linha
    desvio = 1.0 + np.modf((np.arange(m) + 1) * 0.6180339887498949)[0]
    custo1 = eh_art.astype(float)
    custo2 = np.zeros(n_tot)
    custo2[:n] = c
    indptr, indices, dados = A.indptr, A.indices, A.data
    cont = {"it": 0, "deg": 0, "bland": 0, "refat": 0}

    def coluna(q: int) -> np.ndarray:
        v = np.zeros(m)
        v[indices[indptr[q] : indptr[q + 1]]] = dados[indptr[q] : indptr[q + 1]]
        return v

    def tentar(delta: float):
        """Duas fases com lado direito ``b + delta * desvio``. Devolve o estado final."""
        bw = b + delta * escala_b * desvio if delta > 0 else b
        base = base_inicial.copy()
        fator = _Base(A, base)
        xB = fator.ftran(bw)
        na_base = np.zeros(n_tot, dtype=bool)
        na_base[base] = True

        def rodar(custo: np.ndarray, fase2: bool) -> str:
            nonlocal xB
            estagnado = 0
            modo_bland = False
            desde_refat = 0
            while True:
                if cont["it"] >= max_iter:
                    return "limite_iteracoes"
                y = fator.btran(custo[base])
                r = custo - AT @ y
                r[na_base] = 0.0
                r[eh_art] = 0.0  # artificial que saiu da base é descartada
                if modo_bland:
                    candidatos = np.flatnonzero(r < -tol)
                    if candidatos.size == 0:
                        return "otimo"
                    q = int(candidatos[0])
                    cont["bland"] += 1
                else:
                    q = int(np.argmin(r))
                    if r[q] >= -tol:
                        return "otimo"
                d = fator.ftran(coluna(q))

                pos = d > tol_pivo
                if fase2:
                    # artificial básica (em nível zero) não pode voltar a crescer
                    trava = eh_art[base] & (d < -tol_pivo)
                else:
                    trava = np.zeros(m, dtype=bool)
                if not (pos.any() or trava.any()):
                    return "ilimitado"
                xpos = np.maximum(xB, 0.0)
                razao = np.full(m, np.inf)
                razao[pos] = xpos[pos] / d[pos]
                razao[trava] = 0.0
                if modo_bland:
                    teta = razao.min()
                    empate = np.flatnonzero(razao <= teta)
                    p = int(empate[np.argmin(base[empate])])
                else:
                    # teste da razão de Harris: admite violar x >= 0 em até `tol` para
                    # poder escolher, entre os quase empatados, o maior pivô
                    folgada = np.full(m, np.inf)
                    folgada[pos] = (xpos[pos] + tol) / d[pos]
                    folgada[trava] = 0.0
                    candidatos = np.flatnonzero(razao <= folgada.min())
                    p = int(candidatos[np.argmax(np.abs(d[candidatos]))])
                    teta = razao[p]

                sai_artificial = bool(eh_art[base[p]])
                xB -= teta * d
                xB[p] = teta
                na_base[base[p]] = False
                base[p] = q
                na_base[q] = True
                fator.atualizar(p, d)
                cont["it"] += 1
                desde_refat += 1

                degenerado = teta * abs(r[q]) <= 1e-13
                if degenerado:
                    cont["deg"] += 1
                # Expulsar uma artificial também é progresso: o número de artificiais
                # básicas só diminui.
                if degenerado and not sai_artificial:
                    estagnado += 1
                    if estagnado >= limite_estagnacao:
                        modo_bland = True
                else:
                    estagnado = 0
                    modo_bland = False

                if desde_refat >= refatorar:
                    fator.refatorar(base)
                    xB = fator.ftran(bw)
                    desde_refat = 0

        it_f1 = 0
        status = "otimo"
        if linhas_art.size > 0:
            inicio = cont["it"]
            status = rodar(custo1, fase2=False)
            it_f1 = cont["it"] - inicio
            if status == "otimo":
                fator.refatorar(base)
                xB = fator.ftran(bw)
                if float(xB[eh_art[base]].sum()) > 1e-7 * escala_b:
                    status = "inviavel"
        if status == "otimo":
            status = rodar(custo2, fase2=True)
        # solução básica do problema original (sem perturbação) para a base final
        fator.refatorar(base)
        xB = fator.ftran(b)
        cont["refat"] += fator.refatoracoes
        x_tot = np.zeros(n_tot)
        x_tot[base] = xB
        y = fator.btran(custo2[base]) * sinal if status == "otimo" else None
        return status, x_tot, y, it_f1

    # A perturbação quebra os empates do teste da razão. Para delta pequeno o bastante,
    # uma base viável no problema perturbado é viável no original; se não for (x < 0
    # ao remover a perturbação), repete com delta menor e, por fim, sem perturbação.
    niveis = [perturbacao, perturbacao * 1e-2, 0.0] if perturbacao > 0 else [0.0]
    it_f1_total = 0
    for delta in niveis:
        try:
            status, x_tot, y, it_f1 = tentar(delta)
        except RuntimeError:  # SuperLU recusou a base: numericamente singular
            status, x_tot, y, it_f1 = "base_singular", np.zeros(n_tot), None, 0
        it_f1_total += it_f1
        negativo = float(max(0.0, -x_tot.min()))
        if status != "otimo" or negativo <= 1e-9 * escala_b or delta == 0.0:
            break

    x = x_tot[:n]
    residuo = float(np.abs(A @ x_tot - b).max()) if m else 0.0
    return ResultadoSimplex(
        status=status,
        x=x,
        objetivo=float(c @ x),
        iteracoes=cont["it"],
        iteracoes_fase1=it_f1_total,
        pivos_degenerados=cont["deg"],
        iteracoes_bland=cont["bland"],
        refatoracoes=cont["refat"],
        tempo_cpu=time.process_time() - t0,
        duais=y,
        inviabilidade=max(residuo, negativo, float(x_tot[eh_art].sum())),
        perturbacao=delta,
    )
