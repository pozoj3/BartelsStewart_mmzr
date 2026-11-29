# gotove_funkcije.jl
#
# Kratka implementacija s gotovim funkcijama
# i usporedba s našom implementacijom iz src/.


module GotoveFunkcije

using LinearAlgebra, Printf

include(joinpath(@__DIR__, "..", "src", "BartelsStewart.jl"))
using .BartelsStewart

"""
    bs_gotovo(A, B, C) -> X

Rješava AX + XB = C s gotovim funkcijama.
"""
function bs_gotovo(A, B, C)
    FA = schur(A)                  # 1. A = Z_A T_A Z_A'  (T_A gornja kvazi-trokutasta)
    FB = schur(B)                  #    B = Z_B T_B Z_B'
    Cp = FA.Z' * C * FB.Z          # 2. C' = Z_A' C Z_B

    # resi T_A Y + Y T_B = scale · C'
    Y, scale = LAPACK.trsyl!('N', 'N', FA.T, FB.T, Cp)

    return FA.Z * (Y / scale) * FB.Z'      # X = Z_A Y Z_B'
end

"""
    lyap_gotovo(A, C) -> X

Rješava AᵀX + XA = C (C simetrična) s gotovim funkcijama; jedna Schurova forma.
"""
function lyap_gotovo(A, C)
    F  = schur(A)                  # A = Z T Z'
    Cp = F.Z' * C * F.Z
    Y, scale = LAPACK.trsyl!('T', 'N', F.T, F.T, Cp)
    X = F.Z * (Y / scale) * F.Z'
    return (X + X') / 2
end


# Usporedba
relres(A, B, C, X) = norm(A*X + X*B - C) / (norm(A)*norm(X) + norm(B)*norm(X))

println("Sylvester AX + XB = C")
for N in [10, 50, 200]
    A, B, C = randn(N, N), randn(N, N), randn(N, N)
    X1 = bartels_stewart(A, B, C)          # nasa implementacija
    X2 = bs_gotovo(A, B, C)                # schur i trsyl!
    X3 = sylvester(A, B, -C)               # juliina funkcija
    t1 = minimum(@elapsed(bartels_stewart(A, B, C)) for _ in 1:3)
    t2 = minimum(@elapsed(bs_gotovo(A, B, C)) for _ in 1:3)
    @printf("  N = %3d: rezidual naš %.1e, gotovi %.1e | razlika naš–gotovi %.1e, gotovi–sylvester %.1e | vrijeme %.4f s vs %.4f s\n",
            N, relres(A, B, C, X1), relres(A, B, C, X2),
            norm(X1 - X2) / norm(X2), norm(X2 - X3) / norm(X3), t1, t2)
end

println("\nLjapunov AᵀX + XA = C")
for N in [10, 50, 200]
    A = randn(N, N); C = randn(N, N); C = C + C'
    X1 = lyapunov_bs(A, C)
    X2 = lyap_gotovo(A, C)
    X3 = lyap(Matrix(A'), -C)              # lyap: AX + XA(t) + C = 0
    @printf("  N = %3d: rezidual gotovi %.1e | razlika naš–gotovi %.1e, gotovi–lyap %.1e\n",
            N, norm(A'*X2 + X2*A - C) / (2norm(A)*norm(X2)),
            norm(X1 - X2) / norm(X2), norm(X2 - X3) / norm(X3))
end

end # module GotoveFunkcije
