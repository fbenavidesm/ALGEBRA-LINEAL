using LinearAlgebra
import Random

"""
    generar_matriz_casi_singular(n::Int, epsilon::Float64=1e-10)

Genera una matriz de tamaño n x n casi singular. La última columna es la suma
de las primeras n-1 columnas más una pequeña perturbación de orden epsilon.
Se utiliza una semilla fija para garantizar que el ejemplo sea reproducible.
"""
function generar_matriz_casi_singular(n::Int, epsilon::Float64=1e-10)
    rng = Random.MersenneTwister(1234) # Semilla fija para reproducibilidad
    A = Random.rand(rng, n, n)
    suma_cols = sum(A[:, 1:(n-1)], dims=2)
    pert = Random.rand(rng, n)
    pert = (pert ./ norm(pert)) * epsilon
    A[:, n] = suma_cols + pert
    return A
end

"""
    resolver_cramer(A::Matrix{Float64}, b::Vector{Float64})

Resuelve el sistema Ax = b utilizando la Regla de Cramer.
"""
function resolver_cramer(A::Matrix{Float64}, b::Vector{Float64})
    n = size(A, 1)
    det_A = det(A)
    x = zeros(n)
    for i in 1:n
        A_i = copy(A)
        A_i[:, i] = b
        x[i] = det(A_i) / det_A
    end
    return x
end
