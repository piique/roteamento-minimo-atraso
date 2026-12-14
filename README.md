# Roteamento de mínimo atraso em redes de comunicação

**Programação Linear e Não Linear: Frank-Wolfe, SUMT e Simplex comparados em instâncias da SNDlib**

Trabalho técnico-científico da disciplina Otimização de Sistemas, PUC Minas, 2026/2.

Autores: Gabriel Batista de Almeida e Pedro Henrique Vilaça Valverde.

## O problema

Decidir por quais enlaces enviar o tráfego de uma rede para que o atraso médio dos pacotes seja
mínimo. O atraso de cada enlace segue o modelo de Kleinrock, `f/(c − f)`, o que torna o problema
não linear e convexo. O trabalho compara:

- dois algoritmos para o modelo não linear, implementados do zero: **Frank-Wolfe** e **SUMT**
  (barreira logarítmica com método de Newton);
- um **Simplex revisado em duas fases**, também implementado do zero, para duas formulações lineares
  do mesmo problema (mínima utilização máxima e aproximação por tangentes);
- solvers de referência: Ipopt, HiGHS, Gurobi e CPLEX, os três últimos chamados pela linguagem AMPL.

As instâncias são três redes reais da SNDlib (Abilene, GÉANT e Germany50), cada uma em três níveis
de carga.

## Conteúdo

| Pasta | O que tem |
|---|---|
| `artigo/` | O artigo em PDF (`artigo.pdf`) e em HTML (`artigo.html`) |
| `apresentacao/` | Apresentação interativa em HTML (16 slides, gráficos em 3D) e os mesmos slides em PDF |
| `codigo/` | Algoritmos, modelo AMPL, experimentos e geração de tabelas e figuras |
| `dados/sndlib/` | As três instâncias da SNDlib, sem alteração |
| `resultados/` | Resultados brutos, históricos por iteração, tabelas, figuras, logs e ambiente |
| `referencias/` | Referências do artigo, com DOI, e o arquivo BibTeX |

A apresentação (`apresentacao/apresentacao-roteamento.html`) abre em qualquer navegador, sem
instalação e sem internet: baixe o arquivo e abra. Setas ou espaço mudam de slide, `N` mostra as
notas e `F` entra em tela cheia.

## Como reproduzir

Instale as bibliotecas de `requirements.txt` e siga `codigo/README.md`. Os algoritmos são
determinísticos: uma nova execução reproduz os valores de objetivo e os números de iterações, e
apenas os tempos variam. Só o `experimentos_ampl.py` exige uma licença do AMPL; os demais scripts
reproduzem todas as tabelas, exceto a dos solvers chamados pelo AMPL.
