module PrimjerZgrada

using LinearAlgebra, Printf
using Plots

include(joinpath(@__DIR__, "..", "src", "BartelsStewart.jl"))
using .BartelsStewart

const IZLAZ = joinpath(@__DIR__, "slike")
mkpath(IZLAZ)
slika(ime) = joinpath(IZLAZ, ime)

n     = 10          # broj katova
m_kat = 1e5         # masa kata [kg]
k_kat = 1e8         # krutost između katova [N/m]
zeta  = 0.02        # prigušenje

M = m_kat * Matrix(1.0I, n, n)
K = k_kat * Matrix(SymTridiagonal(fill(2.0, n), fill(-1.0, n - 1)))
K[n, n] = k_kat

# Rayleighevo prigušenje D = alpha*M + beta*K (2 % na prva dva moda)
omega = sqrt.(eigvals(Symmetric(K), Symmetric(M)))
alpha = 2 * zeta * omega[1] * omega[2] / (omega[1] + omega[2])
beta  = 2 * zeta / (omega[1] + omega[2])
D = alpha * M + beta * K

# prostor stanja x = [q; q']: ulaz sila na vrhu, izlaz pomak vrha
Z, Id = zeros(n, n), Matrix(1.0I, n, n)
A = [Z Id; -(M \ K) -(M \ D)]
B = zeros(2n, 1); B[2n, 1] = 1 / m_kat
C = zeros(1, 2n); C[1, n]  = 1.0

println("Zgrada s $n katova, sustav reda $(2n)")
T1, T2, T3 = 2pi ./ omega[1:3]
@printf("  periodi prva tri moda: %.3f s, %.3f s, %.3f s\n", T1, T2, T3)
lamA = eigvals(A)
@printf("  najveći Re(lambda) od A = %.4f  (< 0 => sustav je stabilan)\n", maximum(real, lamA))

# --- gramijani ------------------------------------------------------------
Q = lyapunov_bs(A, -C' * C)              # A'*Q + Q*A = -C'*C
P = lyapunov_bs(Matrix(A'), -B * B')     # A*P + P*A' = -B*B'

relres(A, X, R) = norm(A' * X + X * A - R) / (2 * norm(A) * norm(X))
@printf("\nGramijan osmotrivosti Q:   rezidual %.1e,  razlika prema lyap %.1e\n",
        relres(A, Q, -C' * C), norm(Q - lyap(Matrix(A'), C' * C)) / norm(Q))
@printf("Gramijan upravljivosti P:  rezidual %.1e,  razlika prema lyap %.1e\n",
        relres(Matrix(A'), P, -B * B'), norm(P - lyap(A, B * B')) / norm(P))

# --- 1) energija izlaza: integral y^2 dt = x0'*Q*x0, provjera simulacijom ---
x0 = [0.01 .* (1:n) ./ n; zeros(n)]      # vrh otklonjen 1 cm
E_ljapunov = dot(x0, Q * x0)

# x(t+dt) = exp(A*dt) * x(t); integral y^2 dt trapeznim pravilom
function simuliraj(A, C, x0, dt, t_kraj)
    Phi = exp(A * dt)
    koraka = round(Int, t_kraj / dt)
    t = dt .* (0:koraka)
    y = zeros(koraka + 1)
    E = zeros(koraka + 1)
    x = copy(x0)
    y[1] = (C * x)[1]
    for k in 1:koraka
        x = Phi * x
        y[k+1] = (C * x)[1]
        E[k+1] = E[k] + dt * (y[k]^2 + y[k+1]^2) / 2
    end
    return t, y, E
end

t, y, E = simuliraj(A, C, x0, 0.005, 150.0)
@printf("\n1) Energija izlaza (integral y^2 dt)\n")
@printf("   iz Ljapunovljeve jednadžbe x0'*Q*x0 = %.8e m^2*s\n", E_ljapunov)
@printf("   iz simulacije (150 s)              = %.8e m^2*s   (relativna razlika %.1e)\n",
        E[end], abs(E[end] - E_ljapunov) / E_ljapunov)

# --- 2) H2-norma na dva načina --------------------------------------------
h2_P = sqrt(tr(C * P * C'))
h2_Q = sqrt(tr(B' * Q * B))
@printf("\n2) H2-norma (sila na vrhu -> pomak vrha)\n")
@printf("   sqrt(tr(C*P*C')) = %.8e,   sqrt(tr(B'*Q*B)) = %.8e   (razlika %.1e)\n",
        h2_P, h2_Q, abs(h2_P - h2_Q) / h2_P)

# --- 3) Hankelove singularne vrijednosti ----------------------------------
hsv = sort(sqrt.(max.(real.(eigvals(P * Q)), 0)); rev = true)
println("\n3) Hankelove singularne vrijednosti sigma_i / sigma_1:")
println("   ", round.(hsv[1:8] ./ hsv[1]; sigdigits = 3), " ...")
@printf("   prve dvije nose %.1f %% zbroja svih -> ponašanje je gotovo cijelo u prvom modu\n",
        100 * sum(hsv[1:2]) / sum(hsv))

# --- 4) Ljapunovljev kriterij stabilnosti ---------------------------------
X = lyapunov_bs(A, -Matrix(1.0I, 2n, 2n))       # A'*X + X*A = -I
@printf("\n4) Stabilnost: najmanja sv. vrijednost od X (A'*X + X*A = -I) = %.3e > 0  =>  A je stabilna\n",
        eigmin(Symmetric(X)))

# bez prigušenja: lambda = +-i*omega, pa lambda_i + lambda_j = 0
A0 = [Z Id; -(M \ K) Z]
lam0 = eigvals(A0)
@printf("   bez prigušenja: min |lambda_i + lambda_j| = %.1e  =>  jednadžba nema jedinstveno rješenje\n",
        minimum(abs(a + b) for a in lam0, b in lam0))

# --- slike ----------------------------------------------------------------
do30 = t .<= 30
p_y = plot(t[do30], 100 .* y[do30]; label = "", xlabel = "t [s]", ylabel = "pomak vrha [cm]",
           title = "Slobodne vibracije nakon otklona", titlefontsize = 10, linewidth = 1)

p_E = plot(t, E; label = "simulacija", xlabel = "t [s]", ylabel = "energija [m^2 s]",
           title = "Energija izlaza", titlefontsize = 10, linewidth = 2, legend = :bottomright)
hline!(p_E, [E_ljapunov]; linestyle = :dash, color = :red, label = "x0'*Q*x0 (Ljapunov)")

pozitivne = findall(>(0), hsv)
p_hsv = scatter(pozitivne, hsv[pozitivne] ./ hsv[1]; yscale = :log10, label = "", ms = 5,
                xlabel = "i", ylabel = "sigma_i / sigma_1", ylims = (1e-6, 2),
                title = "Hankelove singularne vrijednosti", titlefontsize = 10)

savefig(plot(p_y, p_E, p_hsv; layout = (1, 3), size = (1400, 420),
             left_margin = 6Plots.mm, bottom_margin = 6Plots.mm),
        slika("primjer2_zgrada.png"))
println("\n-> ", slika("primjer2_zgrada.png"))

end # module PrimjerZgrada
