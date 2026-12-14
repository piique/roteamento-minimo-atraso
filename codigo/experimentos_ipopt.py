"""Benchmark do PNL com o Ipopt, sem depender da licença do AMPL.

Uso:
    python experimentos_ipopt.py <rede> [--reps 10] [--cargas 0.5 0.7 0.9]

O Ipopt é software livre. O executável usado é o distribuído pelo AMPL
(pacote ``ampl_module_ipopt``), que lê o problema no formato ``.nl``; aqui o arquivo
``.nl`` é escrito pelo Pyomo, com o mesmo modelo de ``ampl/roteamento.mod``
(problema PNL) e o mesmo ponto inicial dos algoritmos próprios.

O tempo de CPU é o do processo do Ipopt (usuário + sistema), medido pelo sistema
operacional; inclui a leitura do ``.nl`` e exclui o tempo do Pyomo.

Saída: ``resultados/brutos/<rede>_ipopt.json``.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import re
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import pyomo.environ as pyo

from experimentos import BRUTOS, RAIZ, estatisticas, log
from modelo import certificado, extrair_fluxos, phi, pl_mlu, ponto_interior
from rede import Rede, ler_sndlib
from simplex import simplex

U_MAX_PNL = 0.999  # mesmo teto de utilização do modelo AMPL (mantém f < cap)


def executavel() -> str:
    import ampl_module_ipopt

    return str(Path(ampl_module_ipopt.__file__).parent / "bin" / "ipopt")


def modelo_pyomo(rede: Rede, X0: np.ndarray) -> pyo.ConcreteModel:
    """PNL de Kleinrock: mesmas variáveis e restrições do problema PNL em AMPL."""
    m = pyo.ConcreteModel()
    m.K = pyo.RangeSet(0, rede.nT - 1)
    m.A = pyo.RangeSet(0, rede.m - 1)
    f0 = X0.sum(axis=0)
    m.x = pyo.Var(m.K, m.A, bounds=(0, None), initialize=lambda _, k, a: float(X0[k, a]))
    m.f = pyo.Var(m.A, bounds=lambda _, a: (0, U_MAX_PNL * float(rede.cap[a])),
                  initialize=lambda _, a: float(f0[a]))
    saem = [np.flatnonzero(rede.cauda == v) for v in range(rede.n)]
    entram = [np.flatnonzero(rede.cabeca == v) for v in range(rede.n)]
    m.conservacao = pyo.ConstraintList()
    for k, t in enumerate(rede.destinos):
        for v in range(rede.n):
            if v != t:
                m.conservacao.add(
                    sum(m.x[k, int(a)] for a in saem[v]) - sum(m.x[k, int(a)] for a in entram[v])
                    == float(rede.D[v, t])
                )
    m.agregacao = pyo.Constraint(m.A, rule=lambda m, a: m.f[a] == sum(m.x[k, a] for k in m.K))
    m.atraso = pyo.Objective(expr=sum(m.f[a] / (float(rede.cap[a]) - m.f[a]) for a in m.A))
    return m


def resolver(rede: Rede, X0: np.ndarray, relaxar_limites: bool = False) -> dict:
    """Resolve com o Ipopt. Por padrão o Ipopt afrouxa os limites das variáveis em
    1e-8 (``bound_relax_factor``) e devolve pontos com x ligeiramente negativo, cujo
    objetivo fica abaixo do ótimo verdadeiro; ``relaxar_limites=False`` desliga isso."""
    m = modelo_pyomo(rede, X0)
    solver = pyo.SolverFactory("ipopt", executable=executavel())
    solver.options["print_level"] = 5
    if not relaxar_limites:
        solver.options["bound_relax_factor"] = 0
    with tempfile.TemporaryDirectory() as pasta:
        arq_log = Path(pasta) / "ipopt.log"
        antes = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        res = solver.solve(m, tee=False, logfile=str(arq_log))
        relogio = time.perf_counter() - t0
        depois = resource.getrusage(resource.RUSAGE_CHILDREN)
        texto = arq_log.read_text(errors="replace")
    cpu = (depois.ru_utime - antes.ru_utime) + (depois.ru_stime - antes.ru_stime)
    it = re.search(r"Number of Iterations\.*:\s*(\d+)", texto)
    versao = re.search(r"Ipopt (\d+\.\d+\.\d+)", texto)
    linear = re.search(r"running with linear solver (\S+)", texto)
    X = np.array([[pyo.value(m.x[k, a]) for a in range(rede.m)] for k in range(rede.nT)])
    return {
        "solver": "ipopt",
        "versao": versao.group(1) if versao else None,
        "solver_linear": linear.group(1).rstrip(".") if linear else None,
        "status": str(res.solver.termination_condition),
        "objetivo": float(pyo.value(m.atraso)),
        "iteracoes": int(it.group(1)) if it else None,
        "tempo_cpu": cpu,
        "tempo_relogio": relogio,
        "X": X,
    }


def repetir(reps: int, rede: Rede, X0: np.ndarray, relaxar_limites: bool = False) -> dict:
    tempos, relogio, ultimo = [], [], None
    for _ in range(reps):
        ultimo = resolver(rede, X0, relaxar_limites)
        tempos.append(ultimo["tempo_cpu"])
        relogio.append(ultimo["tempo_relogio"])
    X = ultimo.pop("X")
    f = X.sum(axis=0)
    ultimo.update(estatisticas(tempos))
    ultimo["tempo_relogio_media"] = float(np.mean(relogio))
    ultimo["residuo_conservacao"] = rede.residuo_conservacao(X)
    ultimo["x_min"] = float(X.min())
    ultimo["utilizacao_max"] = float((f / rede.cap).max())
    ultimo["phi_da_solucao"] = phi(f, rede.cap)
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
    saida = {"rede": nome, "repeticoes": reps, "cargas": {}}
    for rho in cargas:
        rede = base.com_demanda_escalada(rho / alfa0, carga=rho)
        X0 = ponto_interior(rede, X_pl1 * (rho / alfa0))
        r = repetir(reps, rede, X0)
        padrao = repetir(1, rede, X0, relaxar_limites=True)  # opções de fábrica, para registro
        saida["cargas"][f"{rho:.1f}"] = {"pnl": {"ipopt": r, "ipopt_limites_relaxados": padrao}}
        log(f"[{nome}_rho{rho:.1f}] Ipopt com limites relaxados (padrão): obj={padrao['phi_da_solucao']:.12f} "
            f"it={padrao['iteracoes']} x_min={padrao['x_min']:.1e}")
        log(f"[{nome}_rho{rho:.1f}] Ipopt {r['versao']} ({r['solver_linear']}): {r['status']} "
            f"obj={r['phi_da_solucao']:.12f} it={r['iteracoes']} t={r['tempo_cpu_media']:.3f}s "
            f"residuo={r['residuo_conservacao']:.1e} x_min={r['x_min']:.1e}")
        (BRUTOS / f"{nome}_ipopt.json").write_text(json.dumps(saida, indent=1, ensure_ascii=False), encoding="utf-8")
    return saida


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("rede")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--cargas", type=float, nargs="+", default=[0.5, 0.7, 0.9])
    args = ap.parse_args()
    t_inicio = time.time()
    experimento(args.rede, args.reps, args.cargas)
    log(f"[{args.rede}] Ipopt concluído em {time.time() - t_inicio:.0f}s")
