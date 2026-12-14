"""Monta as tabelas do artigo a partir de ``resultados/brutos``.

Uso:
    python tabelas.py

Cada tabela é gravada em ``resultados/tabelas`` em três formatos: ``.csv`` (valores
completos), ``.md`` e ``.html`` (formatados, usados no artigo). Os resultados do Ipopt
(``<rede>_ipopt.json``) e do AMPL (``<rede>_ampl.json``) entram quando existem.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
BRUTOS = RAIZ / "resultados" / "brutos"
HISTORICOS = RAIZ / "resultados" / "historicos"
SAIDA = RAIZ / "resultados" / "tabelas"

REDES = ("abilene", "geant", "germany50")
ROTULO = {"abilene": "Abilene", "geant": "GÉANT", "germany50": "Germany50"}
LIMIARES = (1e-2, 1e-3, 1e-4, 1e-6, 1e-8)
_SOBRESCRITO = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


# ---------------------------------------------------------------- formatação


def dec(x, casas: int = 2) -> str:
    """Decimal com vírgula."""
    if x is None:
        return "–"
    return f"{x:.{casas}f}".replace(".", ",")


def sci(x, casas: int = 1) -> str:
    """Notação científica: 6,6×10⁻⁵."""
    if x is None:
        return "–"
    if x == 0:
        return "0"
    mant, exp = f"{x:.{casas}e}".split("e")
    return f"{mant.replace('.', ',')}×10{str(int(exp)).translate(_SOBRESCRITO)}"


def pct(x, casas: int = 1) -> str:
    """Percentual com vírgula."""
    return "–" if x is None else f"{100 * x:.{casas}f}%".replace(".", ",")


def pct_auto(x) -> str:
    """Percentual com uma casa acima de 1% e duas abaixo."""
    if x is None:
        return "–"
    return pct(x, 1) if abs(x) >= 0.01 else pct(x, 2)


def tempo(x) -> str:
    """Segundos com três algarismos significativos."""
    if x is None:
        return "–"
    if x >= 100:
        return dec(x, 0)
    if x >= 10:
        return dec(x, 1)
    if x >= 1:
        return dec(x, 2)
    if x >= 0.01:
        return dec(x, 3)
    return dec(x, 4)


def mais_menos(media, desvio) -> str:
    """Média ± desvio padrão; desvios que arredondariam para zero viram '< 0,0001'."""
    dp = tempo(desvio) if desvio >= 5e-5 else "&lt;0,0001"
    return f"{tempo(media)} ± {dp}"


def inteiro(x) -> str:
    return "–" if x is None else f"{int(x):,}".replace(",", ".")


def gravar(nome: str, cabecalho: list[str], linhas: list[list], brutas: list[dict] | None = None) -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    md = ["| " + " | ".join(cabecalho) + " |", "|" + "|".join("---" for _ in cabecalho) + "|"]
    md += ["| " + " | ".join(str(c) for c in linha) + " |" for linha in linhas]
    (SAIDA / f"{nome}.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    # HTML enxuto, que sobrevive ao filtro do editor do Canvas: sem classes nem <style>
    html = ['<table border="1" cellpadding="5" style="border-collapse:collapse;font-size:0.9em;margin-left:auto;margin-right:auto;">', "<thead><tr>"]
    html += [f'<th style="background:#eeeeee;">{c}</th>' for c in cabecalho]
    html.append("</tr></thead><tbody>")
    for linha in linhas:
        celulas = []
        for i, c in enumerate(linha):
            numero = i > 0 and str(c)[:1].isdigit() or str(c)[:1] in "−–"
            celulas.append(f'<td style="text-align:right;">{c}</td>' if numero else f"<td>{c}</td>")
        html.append("<tr>" + "".join(celulas) + "</tr>")
    html.append("</tbody></table>")
    (SAIDA / f"{nome}.html").write_text("\n".join(html) + "\n", encoding="utf-8")

    if brutas:
        campos = list(dict.fromkeys(c for b in brutas for c in b))
        with open(SAIDA / f"{nome}.csv", "w", newline="", encoding="utf-8") as arq:
            w = csv.DictWriter(arq, fieldnames=campos, restval="")
            w.writeheader()
            w.writerows(brutas)


# ---------------------------------------------------------------- leitura


def carregar() -> tuple[dict, dict]:
    proprios, ampl = {}, {}
    for rede in REDES:
        arq = BRUTOS / f"{rede}.json"
        if arq.exists():
            proprios[rede] = json.loads(arq.read_text(encoding="utf-8"))
        arq = BRUTOS / f"{rede}_ampl.json"
        if arq.exists():
            ampl[rede] = json.loads(arq.read_text(encoding="utf-8"))
        # Ipopt chamado diretamente (experimentos_ipopt.py): entra como mais um solver de PNL
        arq = BRUTOS / f"{rede}_ipopt.json"
        if arq.exists():
            destino = ampl.setdefault(rede, {"pl1": {}, "cargas": {}})
            for rho, bloco in json.loads(arq.read_text(encoding="utf-8"))["cargas"].items():
                pnl = destino["cargas"].setdefault(rho, {"pnl": {}, "pl2": {}}).setdefault("pnl", {})
                pnl["ipopt_direto"] = bloco["pnl"]["ipopt"]
                pnl["ipopt_limites_relaxados"] = bloco["pnl"]["ipopt_limites_relaxados"]
    return proprios, ampl


def tem_ampl(ampl: dict) -> bool:
    """Há resultados de solvers chamados pelo AMPL (e não só do Ipopt direto)?"""
    return any(a.get("pl1") for a in ampl.values())


def solvers_pnl(pnl: dict) -> list[tuple[str, dict]]:
    """Solvers externos de PNL com resultado válido, na ordem das tabelas."""
    saida = []
    if valido(pnl.get("ipopt_direto")):
        saida.append(("Ipopt", pnl["ipopt_direto"]))
    elif valido(pnl.get("ipopt")):
        saida.append(("Ipopt (AMPL)", pnl["ipopt"]))
    if valido(pnl.get("knitro")):
        saida.append(("Knitro (AMPL)", pnl["knitro"]))
    return saida


def valido(r: dict | None) -> bool:
    """Resultado utilizável: o solver rodou e não acusou falha (licença, limite de tamanho etc.)."""
    return bool(r) and r.get("status") not in (None, "erro", "failure", "infeasible", "unbounded") and "objetivo" in r


def referencia(bloco: dict, bloco_ampl: dict | None) -> float:
    """Melhor valor conhecido: menor objetivo entre os pontos viáveis de todos os métodos."""
    candidatos = [bloco["referencia"]["objetivo"], bloco["sumt"]["objetivo"], bloco["frank_wolfe"]["objetivo"]]
    for r in (bloco_ampl or {}).get("pnl", {}).values():
        # Solução de solver só conta se respeitar a conservação até 1e-9: abaixo do
        # ótimo com inviabilidade maior não é um ponto do problema.
        if valido(r) and r.get("residuo_conservacao", 1) <= 1e-9 and r.get("x_min", -1) >= -1e-12:
            candidatos.append(r.get("phi_da_solucao", np.inf))
    return float(min(candidatos))


def historico(rede: str, rho: str, metodo: str) -> dict:
    arq = HISTORICOS / f"{rede}_rho{rho}_{metodo}.csv"
    dados = np.genfromtxt(arq, delimiter=",", names=True)
    return {nome: dados[nome] for nome in dados.dtype.names}


def primeiro_abaixo(hist: dict, phi_ref: float, limiar: float):
    """Primeira iteração a partir da qual o erro relativo fica abaixo do limiar até o fim.

    No SUMT o objetivo não é monótono (cada subproblema minimiza a barreira, não Phi),
    então o erro pode cruzar o limiar e voltar; conta-se o cruzamento definitivo.
    """
    erro = (hist["objetivo"] - phi_ref) / phi_ref
    acima = np.flatnonzero(erro > limiar)
    idx = 0 if acima.size == 0 else int(acima[-1]) + 1
    if idx >= erro.size:
        return None, None
    return int(hist["iteracao"][idx]), float(hist["tempo_cpu"][idx])


# ---------------------------------------------------------------- tabelas


def tabela_instancias(proprios: dict) -> None:
    cab = ["Rede", "Nós", "Arcos", "Destinos", "Pares com demanda", "Variáveis do PNL", "Restrições de igualdade", "α₀ (dados originais)"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        b = next(iter(d["cargas"].values()))
        linhas.append([ROTULO[rede], d["nos"], d["arcos"], d["destinos"], d["pares_com_demanda"],
                       inteiro(b["variaveis_pnl"]), inteiro(b["restricoes_pnl"]), dec(d["pl1"]["alfa_dados_originais"], 4)])
        brutas.append({"rede": rede, "nos": d["nos"], "arcos": d["arcos"], "destinos": d["destinos"],
                       "pares_com_demanda": d["pares_com_demanda"], "variaveis_pnl": b["variaveis_pnl"],
                       "restricoes_pnl": b["restricoes_pnl"], "alfa0": d["pl1"]["alfa_dados_originais"]})
    gravar("instancias", cab, linhas, brutas)


def tabela_pnl(proprios: dict, ampl: dict) -> None:
    cab = ["Rede", "ρ", "Método", "Iterações", "Tempo de CPU (s)", "CPU por iteração (ms)", "Φ final", "Erro relativo", "Folga certificada"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            ba = ampl.get(rede, {}).get("cargas", {}).get(rho)
            ref = referencia(b, ba)
            metodos = [("Frank-Wolfe", b["frank_wolfe"]), ("SUMT", b["sumt"])]
            metodos += solvers_pnl((ba or {}).get("pnl", {}))
            for nome, r in metodos:
                valor = r.get("phi_da_solucao", r["objetivo"])
                erro = (valor - ref) / ref
                folga = r["folga_fw_no_ponto"] / valor if "folga_fw_no_ponto" in r else None
                if nome == "SUMT":  # melhor dos dois limites inferiores rigorosos
                    folga = min(folga, (valor - r["limite_inferior_proprio"]) / valor)
                it = r.get("iteracoes")
                t = r["tempo_cpu_media"]
                dp = r["tempo_cpu_desvio"]
                ms = 1e3 * t / it if it else None
                linhas.append([ROTULO[rede], dec(float(rho), 1), nome, inteiro(it), mais_menos(t, dp),
                               dec(ms, 3) if ms is not None else "–", dec(valor, 6), sci(max(erro, 0.0)), sci(folga)])
                brutas.append({"rede": rede, "rho": rho, "metodo": nome, "status": r["status"], "iteracoes": it,
                               "tempo_cpu_media": t, "tempo_cpu_desvio": dp, "ms_por_iteracao": ms, "phi": valor,
                               "phi_referencia": ref, "erro_relativo": erro, "folga_certificada": folga,
                               "residuo_conservacao": r.get("residuo_conservacao"), "utilizacao_max": r.get("utilizacao_max")})
    gravar("pnl", cab, linhas, brutas)


def tabela_precisao(proprios: dict, ampl: dict) -> None:
    cab = ["Rede", "ρ", "Método"] + [f"ε = {sci(l, 0)}" for l in LIMIARES]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            ref = referencia(b, ampl.get(rede, {}).get("cargas", {}).get(rho))
            for nome, chave in (("Frank-Wolfe", "fw"), ("SUMT", "sumt")):
                hist = historico(rede, rho, chave)
                linha = [ROTULO[rede], dec(float(rho), 1), nome]
                bruta = {"rede": rede, "rho": rho, "metodo": nome}
                for limiar in LIMIARES:
                    it, t = primeiro_abaixo(hist, ref, limiar)
                    linha.append("–" if it is None else f"{inteiro(it)} it / {tempo(t)} s")
                    bruta[f"iter_{limiar:g}"] = it
                    bruta[f"tempo_{limiar:g}"] = t
                linhas.append(linha)
                brutas.append(bruta)
    gravar("pnl_precisao", cab, linhas, brutas)


def _linha_pl(rede, rho, problema, nome, r, obj_ref):
    it = r.get("iteracoes")
    t, dp = r["tempo_cpu_media"], r["tempo_cpu_desvio"]
    ms = 1e3 * t / it if it else None
    dif = abs(r["objetivo"] - obj_ref) / abs(obj_ref)
    formatada = [ROTULO[rede], rho, problema, nome, inteiro(it), mais_menos(t, dp),
                 dec(ms, 3) if ms is not None else "–", dec(r["objetivo"], 6), sci(dif) if dif > 0 else "0"]
    bruta = {"rede": rede, "rho": rho, "problema": problema, "solver": nome, "status": r["status"], "iteracoes": it,
             "tempo_cpu_media": t, "tempo_cpu_desvio": dp, "ms_por_iteracao": ms, "objetivo": r["objetivo"],
             "diferenca_relativa": dif, "linhas": r.get("linhas"), "colunas": r.get("colunas")}
    return formatada, bruta


def tabela_pl(proprios: dict, ampl: dict) -> None:
    cab = ["Rede", "ρ", "Problema", "Solver", "Iterações", "Tempo de CPU (s)", "CPU por iteração (ms)", "Objetivo", "Diferença relativa"]
    nomes_ampl = (("highs", "HiGHS (AMPL)"), ("gurobi", "Gurobi (AMPL)"), ("cplex", "CPLEX (AMPL)"))
    linhas, brutas = [], []
    for rede, d in proprios.items():
        a = ampl.get(rede, {})
        obj_ref = d["pl1"]["highs"]["objetivo"]
        dims = f"PL1 ({inteiro(d['pl1']['simplex']['linhas'])}×{inteiro(d['pl1']['simplex']['colunas'])})"
        casos = [("Simplex próprio", d["pl1"]["simplex"]), ("HiGHS (SciPy)", d["pl1"]["highs"])]
        casos += [(n, a.get("pl1", {}).get(s)) for s, n in nomes_ampl]
        for nome, r in casos:
            if valido(r):
                f, b = _linha_pl(rede, "–", dims, nome, r, obj_ref)
                linhas.append(f)
                brutas.append(b)
        for rho, bl in d["cargas"].items():
            ba = a.get("cargas", {}).get(rho, {})
            obj_ref = bl["pl2"]["highs"]["objetivo"]
            dims = f"PL2 ({inteiro(bl['pl2']['simplex']['linhas'])}×{inteiro(bl['pl2']['simplex']['colunas'])})"
            casos = [("Simplex próprio", bl["pl2"]["simplex"]), ("HiGHS (SciPy)", bl["pl2"]["highs"])]
            casos += [(n, ba.get("pl2", {}).get(s)) for s, n in nomes_ampl]
            for nome, r in casos:
                if valido(r):
                    f, b = _linha_pl(rede, dec(float(rho), 1), dims, nome, r, obj_ref)
                    linhas.append(f)
                    brutas.append(b)
    gravar("pl", cab, linhas, brutas)


def tabela_simplex(proprios: dict) -> None:
    """Detalhes internos do Simplex próprio."""
    cab = ["Rede", "ρ", "Problema", "Linhas", "Colunas", "Iterações", "Fase 1", "Pivôs degenerados", "Refatorações", "Inviabilidade final"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        casos = [("–", "PL1", d["pl1"]["simplex"])]
        casos += [(dec(float(rho), 1), "PL2", bl["pl2"]["simplex"]) for rho, bl in d["cargas"].items()]
        for rho, prob, r in casos:
            linhas.append([ROTULO[rede], rho, prob, inteiro(r["linhas"]), inteiro(r["colunas"]), inteiro(r["iteracoes"]),
                           inteiro(r["iteracoes_fase1"]), inteiro(r["pivos_degenerados"]), inteiro(r["refatoracoes"]),
                           sci(r["inviabilidade"])])
            brutas.append({"rede": rede, "rho": rho, "problema": prob,
                           **{k: v for k, v in r.items() if k not in ("tempos_cpu", "utilizacao")}})
    gravar("simplex_detalhes", cab, linhas, brutas)


def tabela_modelos(proprios: dict, ampl: dict) -> None:
    """Quanto custa, em atraso, usar a solução de cada PL no lugar do ótimo do PNL."""
    cab = ["Rede", "ρ", "Φ* (PNL)", "Util. máx. no ótimo", "Excesso de Φ na solução de PL1",
           "Folga do limite inferior de PL2", "Excesso de Φ na solução de PL2", "Util. máx. em PL2"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            ref = referencia(b, ampl.get(rede, {}).get("cargas", {}).get(rho))
            p = b["pl2"]["simplex"]
            exc1 = (b["phi_da_solucao_pl1"] - ref) / ref
            linhas.append([ROTULO[rede], dec(float(rho), 1), dec(ref, 6), dec(b["referencia"]["utilizacao_max"], 4),
                           pct(exc1), pct((ref - p["objetivo"]) / ref), pct((p["phi_da_solucao"] - ref) / ref),
                           dec(p["utilizacao_max"], 4)])
            brutas.append({"rede": rede, "rho": rho, "phi_ref": ref, "util_max_otimo": b["referencia"]["utilizacao_max"],
                           "phi_solucao_pl1": b["phi_da_solucao_pl1"], "excesso_pl1": exc1,
                           "pl2_limite_inferior": p["objetivo"], "pl2_phi_solucao": p["phi_da_solucao"],
                           "pl2_util_max": p["utilizacao_max"], "phi_inicial": b["phi_inicial"]})
    gravar("modelos", cab, linhas, brutas)


def tabela_varredura(proprios: dict, ampl: dict) -> None:
    cab = ["Rede", "ρ", "K", "Linhas do PL", "Folga do limite inferior", "Excesso da solução", "Iterações (HiGHS)", "Tempo (s)"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            ref = referencia(b, ampl.get(rede, {}).get("cargas", {}).get(rho))
            for v in b["pl2_varredura_K"]:
                li = (ref - v["limite_inferior"]) / ref
                ls = (v["phi_da_solucao"] - ref) / ref
                linhas.append([ROTULO[rede], dec(float(rho), 1), v["K"], inteiro(v["linhas"]), pct_auto(li), pct_auto(ls),
                               inteiro(v["iteracoes"]), tempo(v["tempo_cpu"])])
                brutas.append({"rede": rede, "rho": rho, **v, "phi_ref": ref, "folga_inferior": li, "excesso_solucao": ls})
    gravar("pl2_varredura", cab, linhas, brutas)


def tabela_referencia(proprios: dict, ampl: dict) -> None:
    """Valores de referência e concordância entre métodos independentes."""
    cab = ["Rede", "ρ", "Φ* de referência", "Folga certificada da referência", "SUMT − Φ*", "Ipopt − Φ*",
           "Ipopt com limites relaxados − Φ*", "menor x devolvido"]
    tem = lambda s: any(valido(bl.get("pnl", {}).get(s)) for a in ampl.values() for bl in a.get("cargas", {}).values())
    tem_knitro = tem("knitro")
    # Ipopt chamado pelo AMPL: só vira coluna separada quando há também a chamada direta
    tem_ipopt_ampl = tem("ipopt") and tem("ipopt_direto")
    if tem_ipopt_ampl:
        cab[5] = "Ipopt, chamada direta − Φ*"
        cab.insert(6, "Ipopt pelo AMPL − Φ*")
    if tem_knitro:
        cab.append("Knitro − Φ*")
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            r = b["referencia"]
            v = r["objetivo"]
            folga = min(r["folga_fw_no_ponto"], v - r["limite_inferior_proprio"]) / v
            pnl = ampl.get(rede, {}).get("cargas", {}).get(rho, {}).get("pnl", {})
            difs = {}
            for s in ("ipopt_direto", "ipopt", "ipopt_limites_relaxados", "knitro"):
                difs[s] = (pnl[s].get("phi_da_solucao", pnl[s]["objetivo"]) - v) / v if valido(pnl.get(s)) else None
            ipopt = difs["ipopt_direto"] if difs["ipopt_direto"] is not None else difs["ipopt"]
            relaxado = pnl.get("ipopt_limites_relaxados", {})
            ds = (b["sumt"]["objetivo"] - v) / v
            fmt = lambda x: "–" if x is None else (("−" if x < 0 else "") + sci(abs(x)))
            linha = [ROTULO[rede], dec(float(rho), 1), f"{v:.10f}".replace(".", ","), sci(folga), fmt(ds), fmt(ipopt),
                     fmt(difs["ipopt_limites_relaxados"]), fmt(relaxado.get("x_min"))]
            if tem_ipopt_ampl:
                linha.insert(6, fmt(difs["ipopt"]))
            if tem_knitro:
                linha.append(fmt(difs["knitro"]))
            linhas.append(linha)
            brutas.append({"rede": rede, "rho": rho, "phi_referencia": v, "folga_certificada": folga,
                           "sumt_menos_ref": ds, "ipopt_menos_ref": ipopt, "ipopt_ampl_menos_ref": difs["ipopt"],
                           "ipopt_relaxado_menos_ref": difs["ipopt_limites_relaxados"],
                           "ipopt_relaxado_x_min": relaxado.get("x_min"), "knitro_menos_ref": difs["knitro"],
                           "tempo_cpu_referencia": r["tempo_cpu"], "iteracoes_referencia": r["iteracoes"]})
    gravar("referencia", cab, linhas, brutas)


def _casos_pl(proprios: dict, ampl: dict):
    """(rede, rho formatado, problema, resultados próprios, resultados do AMPL) de cada PL."""
    for rede, d in proprios.items():
        a = ampl.get(rede, {})
        yield rede, "–", "PL1", d["pl1"], a.get("pl1", {})
        for rho, bl in d["cargas"].items():
            yield rede, dec(float(rho), 1), "PL2", bl["pl2"], a.get("cargas", {}).get(rho, {}).get("pl2", {})


def tabela_pl_proprio(proprios: dict, ampl: dict) -> None:
    """Simplex próprio contra o HiGHS do SciPy: as três métricas em cada PL."""
    cab = ["Rede", "ρ", "Problema<br>linhas × colunas", "Simplex próprio: iterações", "das quais na Fase 1",
           "tempo de CPU (s)", "ms por iteração", "HiGHS (SciPy): iterações", "tempo de CPU (s)", "ms por iteração"]
    linhas = []
    for rede, rho, prob, proprio, _ in _casos_pl(proprios, ampl):
        sx, hg = proprio["simplex"], proprio["highs"]
        linha = [ROTULO[rede], rho, f"{prob}<br>{inteiro(sx['linhas'])} × {inteiro(sx['colunas'])}"]
        linha += [inteiro(sx["iteracoes"]), inteiro(sx["iteracoes_fase1"])]
        for r in (sx, hg):
            if r is hg:
                linha.append(inteiro(r["iteracoes"]))
            linha += [mais_menos(r["tempo_cpu_media"], r["tempo_cpu_desvio"]).replace(" ± ", "<br>± "),
                      dec(1e3 * r["tempo_cpu_media"] / r["iteracoes"], 3)]
        linhas.append(linha)
    gravar("pl_proprio", cab, linhas)


def tabela_pl_ampl(proprios: dict, ampl: dict) -> None:
    """Solvers chamados pelo AMPL (entram os PLs em que ao menos um deles rodou)."""
    solvers = (("highs", "HiGHS 1.16 (AMPL)"), ("gurobi", "Gurobi 14.0 (AMPL)"), ("cplex", "CPLEX 22.2 (AMPL)"))
    cab = ["Rede", "ρ", "Problema"] + [nome for _, nome in solvers]
    linhas = []
    for rede, rho, prob, _, de_ampl in _casos_pl(proprios, ampl):
        if not any(valido(de_ampl.get(s)) for s, _ in solvers):
            continue
        linha = [ROTULO[rede], rho, prob]
        for chave, _ in solvers:
            r = de_ampl.get(chave)
            linha.append(f"{inteiro(r['iteracoes'])} it / {mais_menos(r['tempo_cpu_media'], r['tempo_cpu_desvio'])} s"
                         if valido(r) else "–")
        linhas.append(linha)
    if linhas:
        gravar("pl_ampl", cab, linhas)


def tabela_inclinacao_fw(proprios: dict, ampl: dict, k_min: int = 100) -> None:
    """Inclinação da reta log(erro) x log(iteração) do Frank-Wolfe, ajustada para k >= k_min."""
    cab = ["Rede", "ρ", f"Inclinação (k ≥ {k_min})", "Iterações usadas no ajuste"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            ref = referencia(b, ampl.get(rede, {}).get("cargas", {}).get(rho))
            h = historico(rede, rho, "fw")
            erro = (h["objetivo"] - ref) / ref
            usar = (h["iteracao"] >= k_min) & (erro > 0)
            incl = float(np.polyfit(np.log(h["iteracao"][usar]), np.log(erro[usar]), 1)[0])
            linhas.append([ROTULO[rede], dec(float(rho), 1), dec(incl, 2).replace("-", "−"), inteiro(int(usar.sum()))])
            brutas.append({"rede": rede, "rho": rho, "k_min": k_min, "inclinacao": incl, "pontos": int(usar.sum())})
    gravar("fw_inclinacao", cab, linhas, brutas)


def tabela_ablacoes() -> None:
    arq = BRUTOS / "ablacoes.json"
    if not arq.exists():
        return
    d = json.loads(arq.read_text(encoding="utf-8"))
    nomes = {"otimo": "ótimo", "limite_iteracoes": "limite de iterações", "base_singular": "base singular",
             "convergiu": "convergiu", "limite_numerico": "limite numérico"}

    cab = ["Rede", "ρ", "Problema", "Com perturbação: iterações", "pivôs degenerados", "tempo (s)",
           "Sem perturbação: situação", "iterações", "pivôs degenerados", "tempo (s)"]
    linhas, brutas = [], []
    for e in d["simplex_sem_perturbacao"]:
        c, sp = e["com"], e["sem"]
        linhas.append([ROTULO[e["rede"]], "–" if e["rho"] is None else dec(e["rho"], 1), e["problema"],
                       inteiro(c["iteracoes"]), inteiro(c["pivos_degenerados"]), tempo(c["tempo_cpu"]),
                       nomes.get(sp["status"], sp["status"]), inteiro(sp["iteracoes"]),
                       inteiro(sp["pivos_degenerados"]), tempo(sp["tempo_cpu"])])
        brutas.append({"rede": e["rede"], "rho": e["rho"], "problema": e["problema"], "linhas": e["linhas"],
                       **{f"com_{k}": v for k, v in c.items()}, **{f"sem_{k}": v for k, v in sp.items()}})
    gravar("ablacao_simplex", cab, linhas, brutas)

    tols = sorted({e["tol"] for e in d["sumt_tolerancias"]}, reverse=True)
    cab = ["Rede", "ρ"] + [f"tol = {sci(t, 0)}" for t in tols]
    linhas = []
    chaves = list(dict.fromkeys((e["rede"], e["rho"]) for e in d["sumt_tolerancias"]))
    for rede, rho in chaves:
        linha = [ROTULO[rede], dec(rho, 1)]
        for t in tols:
            e = next(x for x in d["sumt_tolerancias"] if (x["rede"], x["rho"], x["tol"]) == (rede, rho, t))
            marca = "" if e["status"] == "convergiu" else " (limite numérico)"
            linha.append(f"{sci(e['folga_certificada'])} em {e['iteracoes']} it{marca}")
        linhas.append(linha)
    gravar("ablacao_sumt", cab, linhas, d["sumt_tolerancias"])


def tabela_sumt_solvers(proprios: dict) -> None:
    """Eliminação estruturada (tol 1e-8) contra LU esparsa do KKT (tol 1e-10)."""
    cab = ["Rede", "ρ", "Estruturada: iterações", "ms por iteração", "LU esparsa: iterações", "ms por iteração", "Razão de custo por iteração"]
    linhas, brutas = [], []
    for rede, d in proprios.items():
        for rho, b in d["cargas"].items():
            s, r = b["sumt"], b["referencia"]
            ms_s = 1e3 * s["tempo_cpu_media"] / s["iteracoes"]
            ms_r = 1e3 * r["tempo_cpu"] / r["iteracoes"]
            linhas.append([ROTULO[rede], dec(float(rho), 1), inteiro(s["iteracoes"]), dec(ms_s, 2),
                           inteiro(r["iteracoes"]), dec(ms_r, 1), dec(ms_r / ms_s, 0) + "×"])
            brutas.append({"rede": rede, "rho": rho, "estruturada_iteracoes": s["iteracoes"], "estruturada_ms_it": ms_s,
                           "kkt_iteracoes": r["iteracoes"], "kkt_ms_it": ms_r, "razao": ms_r / ms_s})
    gravar("sumt_solvers", cab, linhas, brutas)


if __name__ == "__main__":
    proprios, ampl = carregar()
    tabela_instancias(proprios)
    tabela_pnl(proprios, ampl)
    tabela_precisao(proprios, ampl)
    tabela_pl(proprios, ampl)
    tabela_simplex(proprios)
    tabela_modelos(proprios, ampl)
    tabela_varredura(proprios, ampl)
    tabela_referencia(proprios, ampl)
    tabela_pl_proprio(proprios, ampl)
    tabela_pl_ampl(proprios, ampl)
    tabela_inclinacao_fw(proprios, ampl)
    tabela_sumt_solvers(proprios)
    tabela_ablacoes()
    print(f"tabelas gravadas em {SAIDA} (redes: {', '.join(proprios)}; Ipopt: {', '.join(r for r in ampl if (BRUTOS / f'{r}_ipopt.json').exists()) or 'ausente'}; "
          f"AMPL: {', '.join(r for r in ampl if ampl[r].get('pl1')) or 'ausente'})")
