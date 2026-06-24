using LinearAlgebra

# Incluir el archivo del módulo Sistemas y cargarlo
include("Sistemas.jl")
using .Sistemas

println("=========================================")
println("   PRUEBA DEL MÓDULO SISTEMAS")
println("=========================================")

# 1. Probar la función ill(n)
n = 4
println("\n1. Generando matriz ill($n) desde el módulo:")
A = ill(n)
display(A)

# Mostrar número de condición
c = cond(A)
println("\nNúmero de condición (L2-norm condition number): $c")

# 2. Probar las funciones de resolución de sistemas
println("\n2. Definiendo vector solución real x_true:")
x_true = [1.0, 2.0, 3.0, 4.0]
display(x_true)

println("\nCalculando vector del lado derecho b = A * x_true:")
b = A * x_true
display(b)

println("\nResolviendo usando gauss_jordan:")
x_solved_p = gauss_jordan(A, b)
display(x_solved_p)
error_p = norm(x_true - x_solved_p)
println("Error (pivoteo parcial): $error_p")

println("\nResolviendo usando gauss_jordane:")
x_solved_e = gauss_jordane(A, b)
display(x_solved_e)
error_e = norm(x_true - x_solved_e)
println("Error (primer pivote no nulo): $error_e")
println("=========================================")
