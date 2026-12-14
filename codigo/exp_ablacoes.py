"""Experimentos complementares que sustentam a discussão de limitações.

Uso:
    python exp_ablacoes.py

(a) Simplex próprio sem a perturbação do lado direito, nos mesmos 12 PLs, com limite
    de 100 mil iterações. Mostra o efeito da degenerescência.
(b) SUMT com a eliminação estruturada em tolerâncias de 1e-6 a 1e-10. Mostra até onde
    a precisão certificada acompanha a cota teórica ``mu n_x``.

Saída: ``resultados/brutos/ablacoes.json``.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import json

from experimentos import BRUTOS, K_PADRAO, RAIZ, U_MAX, log
from modelo import certificado, extrair_fluxos, pl_mlu, pl_tangentes, ponto_interior
from rede import ler_sndlib
from simplex import simplex
from sumt import sumt

REDES = ("abilene", "geant", "germany50")
CARGAS = (0.5, 0.7, 0.9)
TOLERANCIAS = (1e-6, 1e-7, 1e-8, 1e-9, 1e-10)
MAX_ITER_SEM_PERTURBACAO = 100_000


def resumo_simplex(r) -> dict:
    return {
        "status": r.status, "objetivo": r.objetivo, "iteracoes": r.iteracoes,
        "iteracoes_fase1": r.iteracoes_fase1, "pivos_degenerados": r.pivos_degenerados,
        "iteracoes_bland": r.iteracoes_bland, "tempo_cpu": r.tempo_cpu,
        "inviabilidade": r.inviabilidade, "perturbacao": r.perturbacao,
    }


if __name__ == "__main__":
    saida = {"simplex_sem_perturbacao": [], "sumt_tolerancias": []}
    for nome in REDES:
        base = ler_sndlib(RAIZ / "dados" / "sndlib" / f"{nome}.txt")
        pl1 = pl_mlu(base)
        com = simplex(pl1.c, pl1.A_ub, pl1.b_ub, pl1.A_eq, pl1.b_eq)
        sem = simplex(pl1.c, pl1.A_ub, pl1.b_ub, pl1.A_eq, pl1.b_eq, perturbacao=0.0,
                      max_iter=MAX_ITER_SEM_PERTURBACAO)
        saida["simplex_sem_perturbacao"].append(
            {"rede": nome, "rho": None, "problema": "PL1", "linhas": pl1.linhas,
             "com": resumo_simplex(com), "sem": resumo_simplex(sem)}
        )
        log(f"[{nome}] PL1 sem perturbação: {sem.status} it={sem.iteracoes} deg={sem.pivos_degenerados}")
        alfa0 = com.objetivo
        X_pl1 = extrair_fluxos(base, com.x)
        for rho in CARGAS:
            rede = base.com_demanda_escalada(rho / alfa0, carga=rho)
            pl2 = pl_tangentes(rede, K_PADRAO, U_MAX)
            com2 = simplex(pl2.c, pl2.A_ub, pl2.b_ub, pl2.A_eq, pl2.b_eq)
            sem2 = simplex(pl2.c, pl2.A_ub, pl2.b_ub, pl2.A_eq, pl2.b_eq, perturbacao=0.0,
                           max_iter=MAX_ITER_SEM_PERTURBACAO)
            saida["simplex_sem_perturbacao"].append(
                {"rede": nome, "rho": rho, "problema": "PL2", "linhas": pl2.linhas,
                 "com": resumo_simplex(com2), "sem": resumo_simplex(sem2)}
            )
            log(f"[{nome} rho={rho}] PL2 sem perturbação: {sem2.status} it={sem2.iteracoes} deg={sem2.pivos_degenerados}")

            X0 = ponto_interior(rede, X_pl1 * (rho / alfa0))
            for tol in TOLERANCIAS:
                r = sumt(rede, X0, tol=tol)
                folga, _ = certificado(rede, r.f)
                gap = min(folga, r.objetivo - r.limite_inferior) / r.objetivo
                saida["sumt_tolerancias"].append(
                    {"rede": nome, "rho": rho, "tol": tol, "status": r.status, "objetivo": r.objetivo,
                     "iteracoes": r.iteracoes, "tempo_cpu": r.tempo_cpu, "cota_teorica": r.gap_rel,
                     "folga_certificada": gap, "residuo_conservacao": rede.residuo_conservacao(r.X)}
                )
                log(f"[{nome} rho={rho}] SUMT tol={tol:g}: {r.status} it={r.iteracoes} cota={r.gap_rel:.1e} certificada={gap:.1e}")
        (BRUTOS / "ablacoes.json").write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")
