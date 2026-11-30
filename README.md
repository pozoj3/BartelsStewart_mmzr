# BartelsStewart_mmzr

Projekt za kolegij Matematičko modeliranje i znanstveno računanje: Bartels–Stewartov algoritam za rješavanje Sylvesterove jednadžbe u Juliji.

## Pokretanje

Iz mape projekta:

```julia
include("src/BartelsStewart.jl")
using .BartelsStewart

X = bartels_stewart(A, B, C)    # AX + XB = C
X = lyapunov_bs(A, C)           # A'X + XA = C
```

Testovi i primjeri:

```bash
julia test/runtests.jl
julia examples/demo_sylvester.jl
julia examples/primjer_poisson.jl
julia examples/primjer_zgrada.jl
julia examples/gotove_funkcije.jl
```

Primjeri trebaju paket `Plots` (`using Pkg; Pkg.add("Plots")`), a slike spremaju u `examples/slike/`.

## Problem

Za zadane matrice $A$, $B$ i $C$ traži se $X$ takav da je $AX + XB = C$. Rješenje je jedinstveno ako je $\alpha_i + \beta_j \neq 0$ za sve svojstvene vrijednosti $\alpha_i$ od $A$ i $\beta_j$ od $B$.

Algoritam svodi $A$ i $B$ na realnu Schurovu formu, transformiranu jednadžbu rješava blok-supstitucijom i vraća rješenje natrag. Cijena je $\mathcal{O}(m^3 + n^3)$ umjesto $\mathcal{O}((mn)^3)$ za izravno rješavanje.

## Struktura

```text
src/
├── BartelsStewart.jl   # glavni modul
├── hessenberg.jl       # Hessenbergova forma (Householder)
├── schur.jl            # realna Schurova forma (QR algoritam)
├── smallsolve.jl       # mali sustavi za blokove 1x1 i 2x2
├── sylvester.jl        # AX + XB = C
└── lyapunov.jl         # A'X + XA = C
test/runtests.jl        # testovi
examples/               # demo i primjeri primjene
```