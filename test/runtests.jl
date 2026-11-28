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

end

end # module TestBartelsStewart