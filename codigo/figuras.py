"""Gera as figuras do artigo a partir de ``resultados/brutos`` e ``resultados/historicos``.

Uso:
    python figuras.py

Saída em ``resultados/figuras`` (PNG).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tabelas import REDES, ROTULO, carregar, historico, referencia

SAIDA = __import__("pathlib").Path(__file__).resolve().parent.parent / "resultados" / "figuras"

# paleta categórica (ordem fixa) e tons neutros
AZUL, LARANJA, VERDE_AGUA = "#257de0", "#f47230", "#00b894"
TINTA, TINTA2, GRADE, EIXO = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": TINTA,
        "axes.edgecolor": EIXO,
        "axes.labelcolor": TINTA2,
        "axes.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TINTA,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRADE,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": TINTA2,
        "ytick.color": TINTA2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.frameon": False,
        "legend.fontsize": 10,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 160,
    }
)


def _rotulo_fim(ax, x, y, texto, dx=6, dy=0, ha="left"):
    ax.annotate(texto, (x, y), xytext=(dx, dy), textcoords="offset points",
                color=TINTA, fontsize=9, va="center", ha=ha)


def figura_convergencia(proprios, ampl, rho="0.7"):
    """Erro relativo de FW e SUMT por iteração e por tempo de CPU."""
    fig, eixos = plt.subplots(2, 3, figsize=(11, 6.4), sharey=True)
    for j, rede in enumerate(REDES):
        if rho not in proprios.get(rede, {}).get("cargas", {}):
            continue
        bloco = proprios[rede]["cargas"][rho]
        ref = referencia(bloco, ampl.get(rede, {}).get("cargas", {}).get(rho))
        for metodo, nome, cor in (("fw", "Frank-Wolfe", AZUL), ("sumt", "SUMT", LARANJA)):
            h = historico(rede, rho, metodo)
            erro = np.maximum((h["objetivo"] - ref) / ref, 1e-10)
            ok = h["iteracao"] >= 1
            for i, campo in enumerate(("iteracao", "tempo_cpu")):
                ax = eixos[i, j]
                ax.plot(h[campo][ok], erro[ok], color=cor, label=nome)
                ax.plot(h[campo][ok][-1], erro[ok][-1], "o", color=cor, ms=6, mec="white", mew=1.5)
        for i in range(2):
            ax = eixos[i, j]
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(6e-11, 3e1)
            ax.set_yticks([1e-9, 1e-7, 1e-5, 1e-3, 1e-1, 1e1])
            ax.minorticks_off()
        eixos[0, j].set_title(ROTULO[rede])
        eixos[0, j].set_xlabel("iterações")
        eixos[1, j].set_xlabel("tempo de CPU (s)")
    for i in range(2):
        eixos[i, 0].set_ylabel("erro relativo  (Φ − Φ*) / Φ*")
    alcas, rotulos = eixos[0, 0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle(f"Erro relativo do objetivo ao longo da execução, carga ρ = {rho.replace('.', ',')}",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(SAIDA / "fig1_convergencia.png")
    plt.close(fig)


def figura_pl2(proprios, ampl, rho="0.7"):
    """Qualidade da aproximação linear por partes em função do número de tangentes."""
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    for j, rede in enumerate(REDES):
        if rho not in proprios.get(rede, {}).get("cargas", {}):
            continue
        ax = eixos[j]
        bloco = proprios[rede]["cargas"][rho]
        ref = referencia(bloco, ampl.get(rede, {}).get("cargas", {}).get(rho))
        K = np.array([v["K"] for v in bloco["pl2_varredura_K"]])
        inferior = np.array([(ref - v["limite_inferior"]) / ref for v in bloco["pl2_varredura_K"]])
        excesso = np.array([(v["phi_da_solucao"] - ref) / ref for v in bloco["pl2_varredura_K"]])
        ax.plot(K, inferior, "-o", color=AZUL, ms=7, mec="white", mew=1.5, label="folga do limite inferior do PL")
        ax.plot(K, excesso, "-o", color=LARANJA, ms=7, mec="white", mew=1.5, label="excesso de Φ na solução do PL")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(K)
        ax.set_xticklabels([str(k) for k in K])
        ax.set_xlim(3.3, 72)
        ax.set_ylim(2e-4, 1)
        ax.minorticks_off()
        ax.set_title(ROTULO[rede])
        ax.set_xlabel("número de tangentes K")
        _rotulo_fim(ax, K[-1], inferior[-1], f"{100 * inferior[-1]:.1f}%".replace(".", ","), dx=9)
        _rotulo_fim(ax, K[-1], excesso[-1], f"{100 * excesso[-1]:.2f}%".replace(".", ","), dx=9)
    eixos[0].set_ylabel("distância relativa a Φ*")
    alcas, rotulos = eixos[0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(f"Aproximação linear por partes (PL2) em relação ao ótimo do PNL, carga ρ = {rho.replace('.', ',')}",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(SAIDA / "fig3_pl2_tangentes.png")
    plt.close(fig)


def figura_utilizacao(proprios, rho="0.9"):
    """Perfil de utilização dos arcos nas soluções de PL1, PL2 e do PNL."""
    fig, eixos = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    series = (("PL1 (mín. utilização máxima)", AZUL), ("PL2 (K = 8)", LARANJA), ("PNL (ótimo de Kleinrock)", VERDE_AGUA))
    for j, rede in enumerate(REDES):
        if rho not in proprios.get(rede, {}).get("cargas", {}):
            continue
        ax = eixos[j]
        bloco = proprios[rede]["cargas"][rho]
        perfis = (bloco["utilizacao_pl1"], bloco["pl2"]["simplex"]["utilizacao"], bloco["referencia"]["utilizacao"])
        for (nome, cor), u in zip(series, perfis):
            u = np.sort(np.asarray(u))[::-1]
            ax.step(np.arange(1, u.size + 1), u, where="mid", color=cor, label=nome)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.1f}".replace(".", ","))
        ax.set_xlim(0.5, len(perfis[0]) + 0.5)
        ax.set_title(ROTULO[rede])
        ax.set_xlabel("arcos, do mais ao menos utilizado")
    eixos[0].set_ylabel("utilização  f / c")
    alcas, rotulos = eixos[0].get_legend_handles_labels()
    fig.legend(alcas, rotulos, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle(f"Utilização dos arcos em cada modelo, carga ρ = {rho.replace('.', ',')}",
                 fontsize=12.5, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    fig.savefig(SAIDA / "fig2_utilizacao.png")
    plt.close(fig)


if __name__ == "__main__":
    SAIDA.mkdir(parents=True, exist_ok=True)
    proprios, ampl = carregar()
    figura_convergencia(proprios, ampl)
    figura_pl2(proprios, ampl)
    figura_utilizacao(proprios)
    print(f"figuras gravadas em {SAIDA}")
