# Roteamento em redes com fluxos agregados por destino.
# Um único arquivo declara os três problemas (PNL, PL1 e PL2) sobre os mesmos dados.

set NOS;
set ARCOS within {NOS, NOS};
set DEST within NOS;

param cap {ARCOS} > 0;                 # capacidade do arco
param dem {NOS, DEST} >= 0 default 0;  # demanda do nó v para o destino t
param umax default 0.999;              # utilização máxima no PNL (mantém f < cap)

var x {ARCOS, DEST} >= 0;              # fluxo no arco (i,j) com destino t
var f {ARCOS} >= 0;                    # fluxo total no arco

subject to Conservacao {t in DEST, v in NOS: v != t}:
    sum {(v,j) in ARCOS} x[v,j,t] - sum {(i,v) in ARCOS} x[i,v,t] = dem[v,t];

subject to Agregacao {(i,j) in ARCOS}:
    f[i,j] = sum {t in DEST} x[i,j,t];

# ---------- PNL: atraso de Kleinrock (número médio de pacotes no sistema)
minimize Atraso:
    sum {(i,j) in ARCOS} f[i,j] / (cap[i,j] - f[i,j]);

subject to Limite {(i,j) in ARCOS}:
    f[i,j] <= umax * cap[i,j];

# ---------- PL1: mínima utilização máxima
var alfa >= 0;

minimize UtilMax: alfa;

subject to Capacidade {(i,j) in ARCOS}:
    f[i,j] <= alfa * cap[i,j];

# ---------- PL2: aproximação linear por partes do atraso (K tangentes)
param K integer >= 2;
param u {1..K} >= 0, < 1;              # utilizações dos pontos de tangência
var z {ARCOS} >= 0;

minimize AtrasoLinear:
    sum {(i,j) in ARCOS} z[i,j];

subject to Tangente {(i,j) in ARCOS, k in 1..K}:
    z[i,j] >= f[i,j] / (cap[i,j] * (1 - u[k])^2) - u[k]^2 / (1 - u[k])^2;

subject to Teto {(i,j) in ARCOS}:
    f[i,j] <= u[K] * cap[i,j];

problem PNL: x, f, Conservacao, Agregacao, Limite, Atraso;
problem PL1: x, f, alfa, Conservacao, Agregacao, Capacidade, UtilMax;
problem PL2: x, f, z, Conservacao, Agregacao, Tangente, Teto, AtrasoLinear;
