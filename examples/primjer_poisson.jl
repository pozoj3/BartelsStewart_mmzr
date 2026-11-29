#primjer_poisson.jl

# primjer za sylvestrovu jednandzbu
#     -Δu = -(∂²u/∂x² + ∂²u/∂y²) = f(x, y)   na pravokutniku [0, Lx] × [0, Ly]

#npr opisuje stacionarnu temperaturu u ploči

module PrimjerPoisson

using LinearAlgebra, Printf
using Plots

include(joinpath(@__DIR__, "..", "src", "BartelsStewart.jl"))
using .BartelsStewart

const IZLAZ = joinpath(@__DIR__, "slike")
mkpath(IZLAZ)
slika(ime) = joinpath(IZLAZ, ime)

const Lx, Ly = 2.0, 1.0 
# T_k = tridiag(-1, 2, -1)
T(k) = Matrix(SymTridiagonal(fill(2.0, k), fill(-1.0, k - 1)))

"""
    poisson_sustav(N) -> (A, B, x, y, h)

Mreža s korakom h = 1/(N+1) na [0, Lx] × [0, Ly] i matrice A, B Sylvesterove
jednadžbe. `x` (duljine m) i `y` (duljine n) su unutarnje točke mreže.
"""
function poisson_sustav(N)
    h = 1 / (N + 1)
    m = round(Int, Lx / h) - 1
    n = round(Int, Ly / h) - 1
    x = collect(h .* (1:m))
    y = collect(h .* (1:n))
    return T(m) / h^2, T(n) / h^2, x, y, h
end


relres(A, B, C, X) = norm(A*X + X*B - C) / (norm(A)*norm(X) + norm(B)*norm(X))

bartels_stewart(randn(4, 4), randn(3, 3), randn(4, 3))


# Za u(x, y) = sin(2πx/Lx) sin(πy/Ly) vrijedi -Δu = π²(4/Lx² + 1/Ly²) u.
# Greška diskretizacije sheme s 5 točaka je O(h²): kad h prepolovimo, greška
# bi se trebala smanjiti ~4 puta.

u_tocno(x, y) = sin(2π * x / Lx) * sin(π * y / Ly)
f_test(x, y)  = π^2 * (4 / Lx^2 + 1 / Ly^2) * u_tocno(x, y)

println("1a) Konvergencija na problemu s poznatim rješenjem")
Ns = [5, 10, 20, 40, 80]
hs, greske = Float64[], Float64[]
for N in Ns
    A, B, x, y, h = poisson_sustav(N)
    F  = [f_test(xi, yj) for xi in x, yj in y]
    U  = bartels_stewart(A, B, F)
    Ue = [u_tocno(xi, yj) for xi in x, yj in y]
    push!(hs, h)
    push!(greske, maximum(abs, U - Ue))
    @printf("    N = %3d  (mreža %3d × %3d)  h = %.4f   max greška = %.2e   rezidual = %.1e\n",
            N, length(x), length(y), h, greske[end], relres(A, B, F, U))
end
redovi = log2.(greske[1:end-1] ./ greske[2:end]) ./ log2.(hs[1:end-1] ./ hs[2:end])
println("    procijenjeni red konvergencije: ", round.(redovi; digits = 2), "   (teorija: 2)")



# usporedba s izravnim rijesavanjem sustava reda m*n 
println("\n1b) Bartels-Stewart vs. izravno rješavanje sustava reda m*n")
Nd = [5, 10, 15, 20, 30, 40]
nepoznanice, t_bs, t_dir = Int[], Float64[], Float64[]
for N in Nd
    A, B, x, y, h = poisson_sustav(N)
    m, n = length(x), length(y)
    F = randn(m, n)

    t1 = minimum(@elapsed(bartels_stewart(A, B, F)) for _ in 1:3)
    M  = kron(Matrix(1.0I, n, n), A) + kron(Matrix(B'), Matrix(1.0I, m, m))
    t2 = minimum(@elapsed(M \ vec(F)) for _ in 1:3)
    razlika = maximum(abs, reshape(M \ vec(F), m, n) - bartels_stewart(A, B, F))

    push!(nepoznanice, m * n); push!(t_bs, t1); push!(t_dir, t2)
    @printf("    %5d nepoznanica:  Bartels-Stewart %.4f s,  izravno %.4f s  (matrica %6.1f MB),  razlika %.1e\n",
            m * n, t1, t2, sizeof(M) / 2^20, razlika)
end

p_konv = plot(hs, greske; marker = :circle, xscale = :log10, yscale = :log10, xflip = true,
              xticks = (hs, [@sprintf("%.3f", h) for h in hs]),
              label = "max |U - u|", xlabel = "h", ylabel = "greška",
              title = "Konvergencija (shema s 5 točaka)", titlefontsize = 10, legend = :topright)
plot!(p_konv, hs, greske[1] .* (hs ./ hs[1]) .^ 2; linestyle = :dash, color = :gray, label = "~ h^2")

p_vrijeme = plot(nepoznanice, [t_bs t_dir]; marker = :circle, xscale = :log10, yscale = :log10,
                 label = ["Bartels-Stewart" "izravno (Gauss, mn x mn)"],
                 xlabel = "broj nepoznanica m*n", ylabel = "vrijeme [s]",
                 title = "Cijena rješavanja", titlefontsize = 10, legend = :topleft)

savefig(plot(p_konv, p_vrijeme; layout = (1, 2), size = (1000, 420),
             left_margin = 6Plots.mm, bottom_margin = 6Plots.mm),
        slika("primjer1_konvergencija.png"))
println("    -> ", slika("primjer1_konvergencija.png"))


end # module PrimjerPoisson