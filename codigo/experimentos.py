"""Roda os experimentos de uma rede e grava os resultados brutos.

Uso:
    python experimentos.py <rede> [--reps 10] [--cargas 0.5 0.7 0.9]

Para cada rede:
  1. resolve PL1 (mínima utilização máxima) com o Simplex próprio e com o HiGHS;
  2. para cada carga rho, escala as demandas para que a utilização máxima mínima
     seja rho e roda Frank-Wolfe, SUMT, PL2 (Simplex próprio e HiGHS) e a
     referência de alta precisão (SUMT com LU esparsa do sistema KKT).

Todos os algoritmos são determinísticos (não há sementes a fixar). As repetições
servem só para medir a variabilidade do tempo de CPU. Cada processo usa uma thread.

Saídas em ``resultados/``:
  brutos/<rede>.json              todas as execuções, com o tempo de cada repetição
  historicos/<rede>_rho<r>_<metodo>.csv   trajetória por iteração (1ª repetição)
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from frank_wolfe import frank_wolfe
from modelo import (
    certificado,
    extrair_fluxos,
    phi,
    pl_mlu,
    pl_tangentes,
    ponto_interior,
)
from rede import Rede, ler_sndlib
from simplex import simplex
from sumt import sumt

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS = RAIZ / "resultados" / "brutos"
HISTORICOS = RAIZ / "resultados" / "historicos"

TOL_FW = 1e-4
MAX_ITER_FW = 20000
TOL_SUMT = 1e-8
TOL_REFERENCIA = 1e-10
K_PADRAO = 8
K_VARREDURA = (4, 8, 16, 32)
U_MAX = 0.99


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def estatisticas(tempos: list[float]) -> dict:
    t = np.asarray(tempos)
    return {
        "tempos_cpu": [float(v) for v in t],
        "tempo_cpu_media": float(t.mean()),
        "tempo_cpu_desvio": float(t.std(ddof=1)) if t.size > 1 else 0.0,
        "tempo_cpu_min": float(t.min()),
        "tempo_cpu_max": float(t.max()),
    }


def rodar_simplex(pl, reps: int) -> tuple[dict, np.ndarray]:
    tempos, res = [], None
    for _ in range(reps):
        res = simplex(pl.c, pl.A_ub, pl.b_ub, pl.A_eq, pl.b_eq)
        tempos.append(res.tempo_cpu)
    saida = {
        "metodo": "Simplex próprio",
        "status": res.status,
        "objetivo": res.objetivo,
        "iteracoes": res.iteracoes,
        "iteracoes_fase1": res.iteracoes_fase1,
        "pivos_degenerados": res.pivos_degenerados,
        "iteracoes_bland": res.iteracoes_bland,
        "refatoracoes": res.refatoracoes,
        "inviabilidade": res.inviabilidade,
        "perturbacao": res.perturbacao,
        "linhas": pl.linhas,
        "colunas": pl.colunas,
        **estatisticas(tempos),
    }
    return saida, res.x


def rodar_highs(pl, reps: int) -> tuple[dict, np.ndarray]:
    """HiGHS (simplex dual) pela interface do SciPy, no mesmo processo.

    Nas primeiras chamadas de um processo o HiGHS ainda está criando suas threads
    auxiliares, e o tempo de CPU do processo chega a dez vezes o tempo de relógio.
    Por isso há três execuções de aquecimento, descartadas, antes das medidas.
    """
    aquecimento = 3
    tempos, res = [], None
    for i in range(reps + aquecimento):
        t0 = time.process_time()
        res = linprog(
            pl.c, A_ub=pl.A_ub, b_ub=pl.b_ub, A_eq=pl.A_eq, b_eq=pl.b_eq,
            bounds=(0, None), method="highs-ds",
        )
        if i >= aquecimento:
            tempos.append(time.process_time() - t0)
    saida = {
        "metodo": "HiGHS (SciPy)",
        "status": "otimo" if res.status == 0 else res.message,
        "objetivo": float(res.fun),
        "iteracoes": int(res.nit),
        "linhas": pl.linhas,
        "colunas": pl.colunas,
        **estatisticas(tempos),
    }
    return saida, res.x


def salvar_historico(caminho: Path, historico: dict) -> None:
    chaves = list(historico)
    dados = np.column_stack([historico[c] for c in chaves])
    np.savetxt(caminho, dados, delimiter=",", header=",".join(chaves), comments="", fmt="%.17g")


def resumo_pnl(rede: Rede, res) -> dict:
    """Campos comuns a FW e SUMT, com o certificado independente do método."""
    folga, li_fw = certificado(rede, res.f)
    return {
        "metodo": res.metodo,
        "status": res.status,
        "objetivo": res.objetivo,
        "iteracoes": res.iteracoes,
        "limite_inferior_proprio": res.limite_inferior,
        "gap_proprio": res.gap_rel,
        "folga_fw_no_ponto": folga,
        "limite_inferior_fw_no_ponto": li_fw,
        "residuo_conservacao": rede.residuo_conservacao(res.X),
        "x_min": float(res.X.min()),
        "utilizacao_max": float((res.f / rede.cap).max()),
        "utilizacao": [float(v) for v in res.f / rede.cap],
    }


def experimento(nome: str, reps: int, cargas: list[float]) -> dict:
    base = ler_sndlib(RAIZ / "dados" / "sndlib" / f"{nome}.txt")
    saida = {
        "rede": nome,
        "nos": base.n,
        "arcos": base.m,
        "destinos": base.nT,
        "pares_com_demanda": int(np.count_nonzero(base.D)),
        "escala_capacidade": base.escala,
        "repeticoes": reps,
        "parametros": {
            "tol_fw": TOL_FW, "max_iter_fw": MAX_ITER_FW, "tol_sumt": TOL_SUMT,
            "tol_referencia": TOL_REFERENCIA, "K_padrao": K_PADRAO, "u_max": U_MAX,
        },
        "pl1": {},
        "cargas": {},
    }

    # ---------------------------------------------------------------- PL1
    pl1 = pl_mlu(base)
    log(f"[{nome}] PL1 {pl1.linhas}x{pl1.colunas}: Simplex próprio")
    proprio, x_pl1 = rodar_simplex(pl1, reps)
    log(f"[{nome}] PL1: HiGHS")
    highs, _ = rodar_highs(pl1, reps)
    alfa0 = proprio["objetivo"]
    saida["pl1"] = {"alfa_dados_originais": alfa0, "simplex": proprio, "highs": highs}
    log(f"[{nome}] PL1 alfa0={alfa0:.10f} (HiGHS {highs['objetivo']:.10f})")
    X_pl1 = extrair_fluxos(base, x_pl1)

    for rho in cargas:
        rede = base.com_demanda_escalada(rho / alfa0, carga=rho)
        f_pl1 = (X_pl1 * (rho / alfa0)).sum(axis=0)
        X0 = ponto_interior(rede, X_pl1 * (rho / alfa0))
        f0 = X0.sum(axis=0)
        bloco = {
            "phi_da_solucao_pl1": phi(f_pl1, rede.cap),
            "utilizacao_pl1": [float(v) for v in f_pl1 / rede.cap],
            "fator_demanda": rho / alfa0,
            "trafego_total": rede.gama,
            "variaveis_pnl": int(X0.size),
            "restricoes_pnl": int(rede.nT * (rede.n - 1)),
            "phi_inicial": phi(f0, rede.cap),
            "utilizacao_max_inicial": float((f0 / rede.cap).max()),
        }
        etiqueta = f"{nome}_rho{rho:.1f}"

        # ------------------------------------------------------------ referência
        log(f"[{etiqueta}] referência (SUMT, LU esparsa do KKT, tol={TOL_REFERENCIA:g})")
        ref = sumt(rede, X0, tol=TOL_REFERENCIA, solver="kkt")
        bloco["referencia"] = {**resumo_pnl(rede, ref), "tempo_cpu": ref.tempo_cpu}
        phi_ref = ref.objetivo
        log(f"[{etiqueta}] Phi_ref={phi_ref:.12f} ({ref.status}, {ref.tempo_cpu:.1f}s)")

        # ------------------------------------------------------------ Frank-Wolfe
        tempos, fw = [], None
        for i in range(reps):
            fw = frank_wolfe(rede, X0, tol=TOL_FW, max_iter=MAX_ITER_FW)
            tempos.append(fw.tempo_cpu)
            if i == 0:
                salvar_historico(HISTORICOS / f"{etiqueta}_fw.csv", fw.historico)
        bloco["frank_wolfe"] = {**resumo_pnl(rede, fw), **estatisticas(tempos)}
        log(f"[{etiqueta}] FW {fw.status} it={fw.iteracoes} erro={(fw.objetivo - phi_ref) / phi_ref:.2e} t={np.mean(tempos):.2f}s")

        # ------------------------------------------------------------ SUMT
        tempos, sm = [], None
        for i in range(reps):
            sm = sumt(rede, X0, tol=TOL_SUMT)
            tempos.append(sm.tempo_cpu)
            if i == 0:
                salvar_historico(HISTORICOS / f"{etiqueta}_sumt.csv", sm.historico)
        bloco["sumt"] = {
            **resumo_pnl(rede, sm),
            **estatisticas(tempos),
            "iteracoes_externas": sm.extras["iteracoes_externas"],
            "rodadas_refino": sm.extras["rodadas_refino"],
            "mu_final": sm.extras["mu_final"],
        }
        log(f"[{etiqueta}] SUMT {sm.status} it={sm.iteracoes} erro={(sm.objetivo - phi_ref) / phi_ref:.2e} t={np.mean(tempos):.3f}s")

        # ------------------------------------------------------------ PL2
        pl2 = pl_tangentes(rede, K_PADRAO, U_MAX)
        log(f"[{etiqueta}] PL2 K={K_PADRAO} {pl2.linhas}x{pl2.colunas}: Simplex próprio")
        proprio, x2 = rodar_simplex(pl2, reps)
        f2 = extrair_fluxos(rede, x2).sum(axis=0)
        proprio["phi_da_solucao"] = phi(f2, rede.cap)
        proprio["utilizacao_max"] = float((f2 / rede.cap).max())
        proprio["utilizacao"] = [float(v) for v in f2 / rede.cap]
        highs, xh = rodar_highs(pl2, reps)
        fh = extrair_fluxos(rede, xh).sum(axis=0)
        highs["phi_da_solucao"] = phi(fh, rede.cap)
        bloco["pl2"] = {"K": K_PADRAO, "simplex": proprio, "highs": highs}
        log(f"[{etiqueta}] PL2 próprio it={proprio['iteracoes']} t={proprio['tempo_cpu_media']:.2f}s obj={proprio['objetivo']:.9f} | HiGHS {highs['objetivo']:.9f}")

        varredura = []
        for K in K_VARREDURA:
            plk = pl_tangentes(rede, K, U_MAX)
            hk, xk = rodar_highs(plk, 1)
            fk = extrair_fluxos(rede, xk).sum(axis=0)
            varredura.append(
                {
                    "K": K, "linhas": plk.linhas, "colunas": plk.colunas,
                    "limite_inferior": hk["objetivo"], "phi_da_solucao": phi(fk, rede.cap),
                    "utilizacao_max": float((fk / rede.cap).max()),
                    "iteracoes": hk["iteracoes"], "tempo_cpu": hk["tempo_cpu_media"],
                }
            )
        bloco["pl2_varredura_K"] = varredura
        saida["cargas"][f"{rho:.1f}"] = bloco
        gravar(nome, saida)
    return saida


def gravar(nome: str, saida: dict) -> None:
    (BRUTOS / f"{nome}.json").write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rede")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--cargas", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    args = ap.parse_args()
    BRUTOS.mkdir(parents=True, exist_ok=True)
    HISTORICOS.mkdir(parents=True, exist_ok=True)
    t_inicio = time.time()
    gravar(args.rede, experimento(args.rede, args.reps, args.cargas))
    log(f"[{args.rede}] concluído em {time.time() - t_inicio:.0f}s")
