# Modul za testove koda. 

module TestBartelsStewart

using Test, LinearAlgebra

include(joinpath(@__DIR__, "..", "src", "BartelsStewart.jl"))
using .BartelsStewart
using .BartelsStewart: hessenberg_householder, real_schur, block_ranges,
                       solve_small_sylvester, solve_small_lyapunov




# relativni rezidual
relres(A, B, C, X) = norm(A*X + X*B - C) / (norm(A)*norm(X) + norm(B)*norm(X))

@testset "BartelsStewart" begin

    @testset "Mali sustavi" begin
        for p in 1:2, q in 1:2
            A, B, D = randn(p, p), randn(q, q), randn(p, q)
            X = solve_small_sylvester(A, B, D)
            @test A*X + X*B ≈ D
        end
        for n in 1:2
            A = randn(n, n); D = randn(n, n); D = D + D'
            X = solve_small_lyapunov(A, D)
            @test A'*X + X*A ≈ D
            @test X ≈ X'
        end
    end

    @testset "Hessenbergova forma" begin
        A = randn(8, 8)
        H, Q = hessenberg_householder(A)
        @test Q'*Q ≈ I
        @test Q*H*Q' ≈ A
        @test all(H[i, j] == 0 for j in 1:8 for i in j+2:8)
    end

    @testset "Realna Schurova forma" begin
        for n in [1, 2, 3, 5, 10, 30]
            A = randn(n, n)
            T, U = real_schur(A)
            @test U'U ≈ I
            @test UT*U' ≈ A
            @test all(T[i, j] == 0 for j in 1:n for i in j+2:n)
            @test all(length(r) <= 2 for r in block_ranges(T))
            for r in block_ranges(T)
                length(r) == 2 && @test all(!isreal, eigvals(T[r, r]))
            end
            @test sort(eigvals(T), by = z -> (real(z), imag(z))) ≈
                  sort(eigvals(A), by = z -> (real(z), imag(z)))
        end
    end

end

end # module TestBartelsStewart