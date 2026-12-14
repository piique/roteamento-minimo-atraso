# Dados

Três instâncias da SNDlib (Survivable Network Design Library), no formato nativo,
baixadas em 10/12/2026 de <https://sndlib.put.poznan.pl/download/sndlib-networks-native.zip>.

| Arquivo | Rede | Nós | Enlaces | Demandas | SHA-256 |
|---|---|---|---|---|---|
| `sndlib/abilene.txt` | Abilene (backbone acadêmico dos EUA) | 12 | 15 | 132 | `cf951d6a…054db1` |
| `sndlib/geant.txt` | GÉANT (backbone acadêmico europeu) | 22 | 36 | 462 | `ff316c23…b4f4ff` |
| `sndlib/germany50.txt` | Germany50 (rede nacional alemã) | 50 | 88 | 662 | `a295adf2…44c1fe` |

Referência: ORLOWSKI, S.; WESSÄLY, R.; PIÓRO, M.; TOMASZEWSKI, A. SNDlib 1.0 — Survivable
Network Design Library. *Networks*, v. 55, n. 3, p. 276-286, 2010. DOI: 10.1002/net.20371.

## Como os arquivos são interpretados

O leitor está em `codigo/rede.py`. As instâncias foram criadas para projeto de redes
(decidir capacidades), então foi preciso fixar convenções para usá-las em roteamento:

1. Cada enlace vira dois arcos direcionados, cada um com a capacidade total do enlace.
2. A capacidade é a pré-instalada quando ela é positiva (Abilene) ou a do primeiro módulo
   listado (GÉANT: 40000; Germany50: 40).
3. Cada demanda listada é um fluxo direcionado da origem para o destino.
4. Capacidades e demandas são divididas pela maior capacidade da rede.
5. As demandas originais excedem as capacidades (a utilização máxima mínima `α₀` é 60,4 na
   Abilene, 9,2 na GÉANT e 3,2 na Germany50). Para cada carga alvo `ρ ∈ {0,5; 0,7; 0,9}` as
   demandas são multiplicadas por `ρ / α₀`, de modo que a menor utilização máxima possível
   seja exatamente `ρ`.
