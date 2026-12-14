"""Benchmark com solvers do AMPL nas mesmas instâncias de ``experimentos.py``.

Uso:
    python experimentos_ampl.py <rede> [--reps 10] [--cargas 0.5 0.7 0.9]

Requer uma licença AMPL ativa no ambiente (``python -m amplpy.modules activate UUID``);
sem ela o AMPL recusa problemas não lineares com mais de 300 variáveis.

PNL: Ipopt e Knitro, partindo do mesmo ponto inicial dos algoritmos próprios.
PL1 e PL2: HiGHS, Gurobi e CPLEX. Cada resolução usa uma sessão AMPL nova, para que
um solver não herde a base ótima do anterior. Um solver indisponível na licença é
registrado com o erro e o script segue.

Saída: ``resultados/brutos/<rede>_ampl.json``.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import time

import numpy as np

import solvers_ampl
from experimentos import BRUTOS, K_PADRAO, RAIZ, U_MAX, estatisticas, log
from modelo import certificado, extrair_fluxos, phi, pl_mlu, ponto_interior
from rede import Rede, ler_sndlib
from simplex import simplex

SOLVERS_PNL = ("ipopt", "knitro")
SOLVERS_PL = ("highs", "gurobi", "cplex")


def repetir(reps: int, chamada, rede: Rede, nao_linear: bool) -> dict:
    """Roda ``chamada(ampl)`` ``reps`` vezes em sessões novas e resume."""
    tempos, relogio, ultimo = [], [], None
    try:
        for _ in range(reps):
            ampl = solvers_ampl.criar(rede)
            ultimo = chamada(ampl)
            ampl.close()
            tempos.append(ultimo["tempo_cpu"])
            relogio.append(ultimo["tempo_relogio"])
    except Exception as erro:  # solver sem licença, limite do modo demo etc.
        return {"status": "erro", "erro": " ".join(str(erro).split())[:400]}
    X = ultimo.pop("X")
    f = X.sum(axis=0)
    ultimo.update(estatisticas(tempos))
    ultimo["tempo_relogio_media"] = float(np.mean(relogio))
    ultimo["residuo_conservacao"] = rede.residuo_conservacao(X)
    ultimo["x_min"] = float(X.min())
    ultimo["utilizacao_max"] = float((f / rede.cap).max())
    if (rede.cap - f).min() > 0:
        ultimo["phi_da_solucao"] = phi(f, rede.cap)
        if nao_linear:
            folga, li = certificado(rede, f)
            ultimo["folga_fw_no_ponto"] = folga
            ultimo["limite_inferior_fw_no_ponto"] = li
    return ultimo


def experimento(nome: str, reps: int, cargas: list[float]) -> dict:
    base = ler_sndlib(RAIZ / "dados" / "sndlib" / f"{nome}.txt")
    pl1 = pl_mlu(base)
    proprio = simplex(pl1.c, pl1.A_ub, pl1.b_ub, pl1.A_eq, pl1.b_eq)
    alfa0 = proprio.objetivo
    X_pl1 = extrair_fluxos(base, proprio.x)
    saida = {"rede": nome, "repeticoes": reps, "pl1": {}, "cargas": {}}

    for solver in SOLVERS_PL:
        r = repetir(reps, lambda a: solvers_ampl.resolver_pl1(a, base, solver), base, False)
        saida["pl1"][solver] = r
        log(f"[{nome}] PL1 {solver}: {r.get('status')} obj={r.get('objetivo')} it={r.get('iteracoes')} t={r.get('tempo_cpu_media')}")

    for rho in cargas:
        rede = base.com_demanda_escalada(rho / alfa0, carga=rho)
        X0 = ponto_interior(rede, X_pl1 * (rho / alfa0))
        bloco = {"pnl": {}, "pl2": {}}
        etiqueta = f"{nome}_rho{rho:.1f}"
        for solver in SOLVERS_PNL:
            r = repetir(reps, lambda a: solvers_ampl.resolver_pnl(a, rede, solver, X0), rede, True)
            bloco["pnl"][solver] = r
            log(f"[{etiqueta}] PNL {solver}: {r.get('status')} obj={r.get('objetivo')} it={r.get('iteracoes')} t={r.get('tempo_cpu_media')} {r.get('erro', '')[:120]}")
        for solver in SOLVERS_PL:
            r = repetir(
                reps, lambda a: solvers_ampl.resolver_pl2(a, rede, solver, K_PADRAO, U_MAX), rede, False
            )
            bloco["pl2"][solver] = r
            log(f"[{etiqueta}] PL2 {solver}: {r.get('status')} obj={r.get('objetivo')} it={r.get('iteracoes')} t={r.get('tempo_cpu_media')}")
        saida["cargas"][f"{rho:.1f}"] = bloco
        gravar(nome, saida)
    return saida


def gravar(nome: str, saida: dict) -> None:
    (BRUTOS / f"{nome}_ampl.json").write_text(
        json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rede")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--cargas", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    args = ap.parse_args()
    BRUTOS.mkdir(parents=True, exist_ok=True)
    t_inicio = time.time()
    gravar(args.rede, experimento(args.rede, args.reps, args.cargas))
    log(f"[{args.rede}] AMPL concluído em {time.time() - t_inicio:.0f}s")
