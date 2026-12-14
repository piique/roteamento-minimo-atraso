"""Registra o ambiente de execução em ``resultados/ambiente.json``."""

from __future__ import annotations

import json
import platform
import re
import sys
from importlib import metadata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def cpu() -> str:
    try:
        texto = Path("/proc/cpuinfo").read_text()
        return re.search(r"model name\s*:\s*(.+)", texto).group(1).strip()
    except Exception:
        return platform.processor()


def versao(pacote: str) -> str | None:
    try:
        return metadata.version(pacote)
    except metadata.PackageNotFoundError:
        return None


def _sem_titular(texto: str) -> str:
    """Remove "- Nome <e-mail>" de uma linha de licença do AMPL."""
    return re.sub(r"(Licensed to [^<>]*?)\s+-\s+[^<>]*<[^<>]*@[^<>]*>", r"\1", texto)


def solvers_ampl() -> dict:
    """Versão informada por cada solver do AMPL (primeira linha de ``-v``)."""
    saida = {}
    try:
        from amplpy import AMPL

        ampl = AMPL()
        # corta antes do caminho do arquivo de licença, que é local da máquina, e tira o
        # titular da licença (nome e e-mail): fica só a versão, o tipo e a validade
        texto = " ".join(ampl.get_output("option version;").split())
        texto = texto.split("Using license file")[0].replace("\\", "")
        saida["ampl"] = _sem_titular(texto).strip(" '")
        for solver in ("highs", "gurobi", "cplex", "ipopt", "knitro"):
            try:
                texto = " ".join(ampl.get_output(f"shell '{solver} -v';").split())
                texto = texto.split("Using license file")[0].split(" Demo license")[0].split(" Licensed to")[0]
                saida[solver] = _sem_titular(texto).strip()[:120]
            except Exception as erro:
                saida[solver] = f"indisponível: {str(erro)[:80]}"
    except Exception as erro:
        saida["ampl"] = f"indisponível: {str(erro)[:80]}"
    return saida


def highs_do_scipy() -> str | None:
    """Versão do HiGHS embutido no SciPy (o chamado por ``linprog``)."""
    try:
        import scipy.optimize._highspy._core as nucleo

        return ".".join(str(getattr(nucleo, f"HIGHS_VERSION_{p}")) for p in ("MAJOR", "MINOR", "PATCH"))
    except Exception:
        return None


if __name__ == "__main__":
    info = {
        "cpu": cpu(),
        "sistema": f"{platform.system()} {platform.release()}",
        "python": sys.version.split()[0],
        "pacotes": {p: versao(p) for p in ("numpy", "scipy", "matplotlib", "pandas", "pyomo", "amplpy")},
        "modulos_ampl": {
            p: versao(p)
            for p in ("ampl_module_base", "ampl_module_highs", "ampl_module_gurobi",
                      "ampl_module_cplex", "ampl_module_ipopt", "ampl_module_knitro")
        },
        "highs_embutido_no_scipy": highs_do_scipy(),
        "solvers": solvers_ampl(),
        "threads": "1 por processo (OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1; threads=1 nos solvers)",
        "aleatoriedade": "nenhuma: todos os algoritmos são determinísticos; não há sementes",
    }
    destino = RAIZ / "resultados" / "ambiente.json"
    destino.write_text(json.dumps(info, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(info, indent=1, ensure_ascii=False))
