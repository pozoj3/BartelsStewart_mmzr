# Demo: Bartels-Stewartov algoritam za A*X + X*B = C korak po korak

module DemoSylvester

using LinearAlgebra, Random, Printf
using Plots

include(joinpath(@__DIR__, "..", "src", "BartelsStewart.jl"))
using .BartelsStewart
const BS = BartelsStewart

Random.seed!(2026)
const IZLAZ = joinpath(@__DIR__, "slike")
mkpath(IZLAZ)
slika(ime) = joinpath(IZLAZ, ime)

# --- pomoćne funkcije za crtanje ------------------------------------------
logabs(M) = log10.(max.(abs.(M), 1e-16))      # nule postaju -16

function crtaj_matricu(Z, naslov; clims = (-16, 1), boje = :viridis)
    m, n = size(Z)
    heatmap(Z; yflip = true, aspect_ratio = :equal, c = boje, clims = clims,
            xlims = (0.5, n + 0.5), ylims = (0.5, m + 0.5),
            title = naslov, titlefontsize = 10, framestyle = :box,
            colorbar_title = "log10|a_ij|")
end

function okvir!(p, retci, stupci, boja; debljina = 2)
    x0, x1 = first(stupci) - 0.5, last(stupci) + 0.5
    y0, y1 = first(retci) - 0.5, last(retci) + 0.5
    plot!(p, Shape([x0, x1, x1, x0], [y0, y0, y1, y1]);
          fillalpha = 0, linecolor = boja, linewidth = debljina, label = "")
end

function okviri_blokova!(p, blokovi)
    for r in blokovi
        okvir!(p, r, r, :red)
    end
    p
end

relres(A, B, C, X) = norm(A*X + X*B - C) / (norm(A)*norm(X) + norm(B)*norm(X))

# --- 0. testni problem s poznatim svojstvenim vrijednostima ----------------
rot(theta) = [cos(theta) -sin(theta); sin(theta) cos(theta)]
blokdiag(Ms...) = cat(Ms...; dims = (1, 2))
slucajna_ortogonalna(n) = Matrix(qr(randn(n, n)).Q)

A0 = blokdiag(2rot(0.4), fill(-1.0, 1, 1), 3rot(1.2), fill(1.5, 1, 1), 1.2rot(2.0))
B0 = blokdiag(2.5rot(0.9), fill(0.7, 1, 1), fill(2.0, 1, 1), 1.5rot(2.5))
m, n = size(A0, 1), size(B0, 1)

A0 += triu(randn(m, m), 2)      # da matrica ne bude normalna
B0 += triu(randn(n, n), 2)

Q1, Q2 = slucajna_ortogonalna(m), slucajna_ortogonalna(n)
A = Q1 * A0 * Q1'
B = Q2 * B0 * Q2'
C = randn(m, n)

println("Problem: A je $(m)x$(m), B je $(n)x$(n), C je $(m)x$(n)")

# --- 1. Schurove forme -----------------------------------------------------
TAt, U = BS.schur_form(transpose(A))
Al = Matrix(transpose(TAt))              # donja forma od A
Bu, V = BS.schur_form(B)                 # gornja forma od B

rA = BS.block_ranges(Al; lower = true)
rB = BS.block_ranges(Bu)
println("Korak 1: blokovi od A' = ", rA)
println("         blokovi od B' = ", rB)
@printf("         norm(U'*A*U - Al) = %.1e,  norm(V'*B*V - Bu) = %.1e\n",
        norm(U'*A*U - Al), norm(V'*B*V - Bu))

p1 = crtaj_matricu(logabs(A),  "A (puna matrica)")
p2 = okviri_blokova!(crtaj_matricu(logabs(Al), "A' = U'AU (donja forma)"), rA)
p3 = crtaj_matricu(logabs(B),  "B (puna matrica)")
p4 = okviri_blokova!(crtaj_matricu(logabs(Bu), "B' = V'BV (gornja forma)"), rB)
savefig(plot(p1, p2, p3, p4; layout = (2, 2), size = (1000, 900)),
        slika("01_schurove_forme.png"))
println("         -> ", slika("01_schurove_forme.png"))

# --- 2. transformirana desna strana ---------------------------------------
Cp = U' * C * V
println("Korak 2: C' = U'CV izračunat")

# --- 3. blok-supstitucija, sa slikom nakon svakog bloka --------------------
Y = copy(Cp)
izracunato = falses(m, n)
redoslijed = fill(NaN, m, n)
anim = Animation()
korak = 0

for jl in rB, ik in rA
    global korak += 1
    above = 1:first(ik)-1
    left  = 1:first(jl)-1

    D = Y[ik, jl] - Al[ik, above] * Y[above, jl] - Y[ik, left] * Bu[left, jl]
    Y[ik, jl] = BS.solve_small_sylvester(Al[ik, ik], Bu[jl, jl], D)

    izracunato[ik, jl] .= true
    redoslijed[ik, jl] .= korak

    # crveno = trenutni blok, narančasto = blokovi o kojima ovisi
    Z = ifelse.(izracunato, logabs(Y), NaN)
    p = crtaj_matricu(Z, "Korak 3.$korak: blok X'[$ik, $jl]")
    isempty(above) || okvir!(p, above, jl, :orange)
    isempty(left)  || okvir!(p, ik, left, :orange)
    okvir!(p, ik, jl, :red; debljina = 3)
    frame(anim, p)
end
gif(anim, slika("02_blok_supstitucija.gif"); fps = 1)
println("Korak 3: $korak blokova izračunato -> ", slika("02_blok_supstitucija.gif"))

Xp = BS.solve_quasitriangular_sylvester!(Al, Bu, copy(Cp))
@printf("         razlika prema solve_quasitriangular_sylvester!: %.1e\n", norm(Y - Xp))

# --- 4. povratak na polazni X ---------------------------------------------
X = U * Y * V'
@printf("Korak 4: relativni rezidual = %.2e\n", relres(A, B, C, X))
@printf("         razlika prema bartels_stewart:      %.1e\n", norm(X - bartels_stewart(A, B, C)))
@printf("         razlika prema LinearAlgebra.sylvester: %.1e\n", norm(X - sylvester(A, B, -C)))

p_red = heatmap(redoslijed; yflip = true, aspect_ratio = :equal, c = :blues,
                xlims = (0.5, n + 0.5), ylims = (0.5, m + 0.5), colorbar = false,
                title = "Redoslijed računanja blokova od X'", titlefontsize = 10,
                framestyle = :box)
for jl in rB, ik in rA
    okvir!(p_red, ik, jl, :black; debljina = 1)
    k = Int(redoslijed[first(ik), first(jl)])
    annotate!(p_red, [((first(jl) + last(jl)) / 2, (first(ik) + last(ik)) / 2,
                       text(string(k), 10, :black))])
end
p_X = heatmap(X; yflip = true, aspect_ratio = :equal, c = :balance,
              clims = (-maximum(abs, X), maximum(abs, X)),
              xlims = (0.5, n + 0.5), ylims = (0.5, m + 0.5),
              title = "Rješenje X", titlefontsize = 10, framestyle = :box)
savefig(plot(p_red, p_X; layout = (1, 2), size = (1000, 450)),
        slika("03_redoslijed_i_rjesenje.png"))
println("         -> ", slika("03_redoslijed_i_rjesenje.png"))

# --- svojstvene vrijednosti: alpha_i + beta_j != 0 -------------------------
alpha = eigvals(A)
beta  = eigvals(B)
p_eig = scatter(real.(alpha), imag.(alpha); label = "alpha_i (od A)", marker = :circle, ms = 7,
                xlabel = "Re", ylabel = "Im", aspect_ratio = :equal, framestyle = :origin,
                title = "alpha_i i -beta_j se ne preklapaju => alpha_i + beta_j != 0", titlefontsize = 10)
scatter!(p_eig, real.(-beta), imag.(-beta); label = "-beta_j (od B)", marker = :xcross, ms = 8)
savefig(p_eig, slika("04_svojstvene_vrijednosti.png"))
@printf("Najmanji |alpha_i + beta_j| = %.3f\n", minimum(abs(a + b) for a in alpha, b in beta))
println("         -> ", slika("04_svojstvene_vrijednosti.png"))

# --- točnost i brzina za razne veličine -----------------------------------
println("\nMjerenje za razne veličine ...")
velicine = [10, 20, 40, 80, 160]
t_nas, t_ugr, t_jl = Float64[], Float64[], Float64[]
r_nas, r_jl = Float64[], Float64[]

bartels_stewart(randn(5, 5), randn(5, 5), randn(5, 5))     # zagrijavanje
sylvester(randn(5, 5), randn(5, 5), randn(5, 5))

for N in velicine
    An, Bn, Cn = randn(N, N), randn(N, N), randn(N, N)
    push!(t_nas, minimum(@elapsed(bartels_stewart(An, Bn, Cn)) for _ in 1:3))
    push!(t_ugr, minimum(@elapsed(bartels_stewart(An, Bn, Cn; builtin_schur = true)) for _ in 1:3))
    push!(t_jl,  minimum(@elapsed(sylvester(An, Bn, -Cn)) for _ in 1:3))
    push!(r_nas, relres(An, Bn, Cn, bartels_stewart(An, Bn, Cn)))
    push!(r_jl,  relres(An, Bn, Cn, sylvester(An, Bn, -Cn)))
    @printf("  N = %4d:  vrijeme %.4f s (naš Schur), %.4f s (ugrađeni Schur), %.4f s (Julia)   rezidual %.1e\n",
            N, t_nas[end], t_ugr[end], t_jl[end], r_nas[end])
end

ref = t_nas[end] .* (velicine ./ velicine[end]) .^ 3      # pravac ~ N^3

p_t = plot(velicine, [t_nas t_ugr t_jl]; marker = :circle, xscale = :log10, yscale = :log10,
           label = ["naš real_schur" "LinearAlgebra.schur" "LinearAlgebra.sylvester"],
           xticks = (velicine, string.(velicine)),
           xlabel = "N", ylabel = "vrijeme [s]", title = "Vrijeme izvođenja", titlefontsize = 10,
           legend = :topleft)
plot!(p_t, velicine, ref; linestyle = :dash, color = :gray, label = "~ N^3")

p_r = plot(velicine, [r_nas r_jl]; marker = :circle, xscale = :log10, yscale = :log10,
           label = ["bartels_stewart" "LinearAlgebra.sylvester"], ylims = (1e-18, 1e-12),
           xticks = (velicine, string.(velicine)),
           xlabel = "N", ylabel = "relativni rezidual", title = "Točnost", titlefontsize = 10)
hline!(p_r, [eps()]; linestyle = :dash, color = :gray, label = "eps()")

savefig(plot(p_t, p_r; layout = (1, 2), size = (1000, 420),
             left_margin = 6Plots.mm, bottom_margin = 6Plots.mm),
        slika("05_tocnost_i_brzina.png"))
println("-> ", slika("05_tocnost_i_brzina.png"))
println("\nGotovo.")

end # module DemoSylvester