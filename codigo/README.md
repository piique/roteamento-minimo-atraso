# Código

Tudo roda com o Python do ambiente virtual da pasta do trabalho (`../.venv`), a partir desta pasta.

## Instalação

```bash
uv venv --python 3.12 ../.venv
uv pip install --python ../.venv/bin/python -r ../requirements.txt --extra-index-url https://pypi.ampl.com
```

Os solvers do AMPL (`ampl_module_*`) vêm do índice `pypi.ampl.com`. Sem licença, o AMPL roda em modo de
demonstração, com limite de tamanho; para ativar uma licença: `../.venv/bin/python -m amplpy.modules activate <UUID>`.
Os resultados do artigo usaram a licença acadêmica (AMPL for Academics), que cobre HiGHS, Gurobi, CPLEX e Ipopt, mas não o Knitro.
Só o `experimentos_ampl.py` depende dela.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `rede.py` | Leitura das instâncias da SNDlib e carregamento "tudo ou nada" por caminhos mínimos |
| `modelo.py` | Função de atraso e derivadas, certificados (limites inferiores), montagem de PL1 e PL2 |
| `frank_wolfe.py` | Frank-Wolfe (desvio de fluxo) com busca linear exata |
| `sumt.py` | SUMT com barreira logarítmica; passo de Newton por eliminação estruturada ou por LU esparsa do KKT |
| `simplex.py` | Simplex revisado em duas fases (LU esparsa, Harris, Bland, perturbação) |
| `ampl/roteamento.mod`, `solvers_ampl.py` | Modelo AMPL dos três problemas e chamadas aos solvers |
| `experimentos.py` | Algoritmos próprios e HiGHS (SciPy) em uma rede: `python experimentos.py abilene --reps 10` |
| `experimentos_ipopt.py` | Ipopt no PNL, com `.nl` escrito pelo Pyomo (não depende da licença do AMPL) |
| `experimentos_ampl.py` | HiGHS, Gurobi, CPLEX, Ipopt e Knitro pelo AMPL (o que a licença permitir) |
| `exp_ablacoes.py` | Simplex sem perturbação e SUMT em várias tolerâncias |
| `tabelas.py`, `figuras.py` | Tabelas (`resultados/tabelas`) e figuras (`resultados/figuras`) do artigo |
| `ambiente.py` | Grava processador e versões em `resultados/ambiente.json` |

## Reproduzir tudo

```bash
for r in abilene geant germany50; do
  ../.venv/bin/python experimentos.py $r --reps 10        # ~3 min, ~3 min, ~25 min
  ../.venv/bin/python experimentos_ipopt.py $r --reps 10  # segundos a ~3 min
  ../.venv/bin/python experimentos_ampl.py $r --reps 10   # segundos
done
../.venv/bin/python exp_ablacoes.py                       # ~6 min
../.venv/bin/python tabelas.py && ../.venv/bin/python figuras.py
../.venv/bin/python ambiente.py
../.venv/bin/python ../artigo/montar.py
```

Os algoritmos são determinísticos (sem números aleatórios, logo sem sementes): valores de objetivo e
contagens de iterações se repetem exatamente; só os tempos variam. Cada processo usa uma única thread.
