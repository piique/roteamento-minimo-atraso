"""Benchmark com solvers estabelecidos, chamados pelo AMPL (amplpy).

Os três problemas estão em ``ampl/roteamento.mod``. Cada função devolve um
dicionário com status, objetivo, iterações e tempos informados pelo AMPL:
``_solve_time`` (CPU do solver) e ``_solve_elapsed_time`` (relógio).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from modelo import pontos_tangencia
from rede import Rede

MODELO = Path(__file__).parent / "ampl" / "roteamento.mod"

# opções por solver: uma thread e saída suficiente para ler o nº de iterações
OPCOES = {
    # bound_relax_factor=0: sem isso o Ipopt afrouxa x >= 0 em 1e-8 e devolve um
    # ponto ligeiramente inviável, com objetivo abaixo do ótimo verdadeiro
    "ipopt": "print_level=5 bound_relax_factor=0",
    "knitro": "outlev=1 threads=1",
    "highs": "outlev=0 threads=1",
    "gurobi": "outlev=0 threads=1",
    "cplex": "outlev=0 threads=1",
}

_PADROES_ITER = [
    r"Number of Iterations\.*:\s*(\d+)",  # Ipopt
    r"(\d+)\s+iterations;",  # Knitro
    r"(\d+)\s+simplex iterations",  # HiGHS, Gurobi, CPLEX
    r"(\d+)\s+barrier iterations",
]


def criar(rede: Rede):
    """Carrega o modelo e os dados da rede em uma sessão AMPL."""
    from amplpy import AMPL

    ampl = AMPL()
    ampl.read(str(MODELO))
    nos = list(range(rede.n))
    ampl.set["NOS"] = nos
    ampl.set["ARCOS"] = list(zip(rede.cauda.tolist(), rede.cabeca.tolist()))
    ampl.set["DEST"] = rede.destinos.tolist()
    ampl.param["cap"] = {
        (int(i), int(j)): float(c) for i, j, c in zip(rede.cauda, rede.cabeca, rede.cap)
    }
    ampl.param["dem"] = {
        (int(v), int(t)): float(rede.D[v, t])
        for t in rede.destinos
        for v in range(rede.n)
        if rede.D[v, t] > 0
    }
    return ampl


def _iteracoes(texto: str) -> int | None:
    for padrao in _PADROES_ITER:
        achou = re.search(padrao, texto)
        if achou:
            return int(achou.group(1))
    return None


def _resolver(ampl, problema: str, objetivo: str, solver: str, rede: Rede, opcoes: str = "") -> dict:
    ampl.eval(f"problem {problema};")
    ampl.set_option("solver", solver)
    ampl.set_option(f"{solver}_options", (OPCOES.get(solver, "") + " " + opcoes).strip())
    saida = ampl.get_output("solve;")
    mensagem = ampl.get_value("solve_message")
    x = ampl.get_variable("x")
    X = np.zeros((rede.nT, rede.m))
    valores = x.get_values().to_dict()
    pos_t = {int(t): k for k, t in enumerate(rede.destinos)}
    for (i, j, t), v in valores.items():
        X[pos_t[int(t)], rede.arco_de[int(i), int(j)]] = v
    return {
        "solver": solver,
        "status": ampl.get_value("solve_result"),
        "objetivo": float(ampl.get_objective(objetivo).value()),
        "iteracoes": _iteracoes(saida + "\n" + mensagem),
        "tempo_cpu": float(ampl.get_value("_solve_time")),
        "tempo_relogio": float(ampl.get_value("_solve_elapsed_time")),
        "mensagem": " ".join(mensagem.split())[:300],
        "X": X,
    }


def resolver_pnl(ampl, rede: Rede, solver: str, X0: np.ndarray | None = None, opcoes: str = "") -> dict:
    """PNL de Kleinrock. ``X0`` (|T|, m), se dado, é o ponto inicial."""
    if X0 is not None:
        x = ampl.get_variable("x")
        x.set_values(
            {
                (int(rede.cauda[a]), int(rede.cabeca[a]), int(t)): float(X0[k, a])
                for k, t in enumerate(rede.destinos)
                for a in range(rede.m)
            }
        )
        f0 = X0.sum(axis=0)
        ampl.get_variable("f").set_values(
            {(int(rede.cauda[a]), int(rede.cabeca[a])): float(f0[a]) for a in range(rede.m)}
        )
    return _resolver(ampl, "PNL", "Atraso", solver, rede, opcoes)


def resolver_pl1(ampl, rede: Rede, solver: str, opcoes: str = "") -> dict:
    return _resolver(ampl, "PL1", "UtilMax", solver, rede, opcoes)


def resolver_pl2(ampl, rede: Rede, solver: str, K: int, u_max: float = 0.99, opcoes: str = "") -> dict:
    u = pontos_tangencia(K, u_max)
    ampl.param["K"] = K
    ampl.param["u"] = {k + 1: float(v) for k, v in enumerate(u)}
    return _resolver(ampl, "PL2", "AtrasoLinear", solver, rede, opcoes)
