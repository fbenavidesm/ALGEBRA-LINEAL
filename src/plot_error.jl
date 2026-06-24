using LinearAlgebra
using Statistics
using CairoMakie

# ==============================================================================
# CONFIGURACIÓN DEL BENCHMARK
# ==============================================================================
# Cambiar 'COMPLETO' a true si se desea evaluar todos los n = 1:1000 de uno en uno.
# Con COMPLETO = false se usa un paso de 10 (n = 1, 10, 20, ..., 1000) para que 
# la ejecución tarde pocos segundos, manteniendo la fidelidad del gráfico.
COMPLETO = true
N_MAX = 800
INSTANCIAS = 4
PASO = COMPLETO ? 1 : 10

# Cargar funciones del proyecto
src_dir = @__DIR__
include(joinpath(src_dir, "ill.jl"))
include(joinpath(src_dir, "gauss_jordan.jl"))
include(joinpath(src_dir, "gauss_jordane.jl"))

println("=========================================================")
println("   BENCHMARK: COMPARACIÓN DE ERRORES NUMÉRICOS")
println("=========================================================")
println("Paso (step): $PASO")
println("Número de instancias por tamaño: $INSTANCIAS")
println("Tamaño máximo (n): $N_MAX")
println("=========================================================")

# Listas para guardar las medias por tamaño n
sizes = 5:PASO:N_MAX
errors_jordan_mean = Float64[]
errors_jordane_mean = Float64[]
errors_julia_mean = Float64[]

# Listas para guardar todos los puntos individuales (para gráfico de dispersión de fondo)
scatter_sizes = Int[]
scatter_jordan = Float64[]
scatter_jordane = Float64[]
scatter_julia = Float64[]

# Ejecución del benchmark
for n in sizes
    if n % 100 == 0 || n == 1 || n == N_MAX
        println("Procesando tamaño n = $n...")
    end
    
    # Errores para las instancias de este n
    n_errs_jordan = Float64[]
    n_errs_jordane = Float64[]
    n_errs_julia = Float64[]
    
    for inst in 1:INSTANCIAS
        # Generar matriz mal condicionada usando la función ill(n)
        # ill(n) requiere la matriz Identidad (I) de LinearAlgebra
        A = ill(n)
        s = ones(n)
        b = A * s
        
        # 1. Gauss-Jordan con Pivoteo Parcial (gauss_jordan.jl)
        err_j = try
            x_j = gauss_jordan(A, b)
            diff = norm(x_j - s, Inf)
            diff < 1e-16 ? 16.0 : -log10(diff)
        catch e
            NaN
        end
        
        # 2. Gauss-Jordan con Pivoteo Simple (gauss_jordane.jl)
        err_je = try
            x_je = gauss_jordane(A, b)
            diff = norm(x_je - s, Inf)
            diff < 1e-16 ? 16.0 : -log10(diff)
        catch e
            NaN
        end
        
        # 3. Julia A \ b
        err_jl = try
            x_jl = A \ b
            diff = norm(x_jl - s, Inf)
            diff < 1e-16 ? 16.0 : -log10(diff)
        catch e
            NaN
        end
        
        # Guardar puntos individuales
        push!(scatter_sizes, n)
        push!(scatter_jordan, err_j)
        push!(scatter_jordane, err_je)
        push!(scatter_julia, err_jl)
        
        # Guardar para promedio
        push!(n_errs_jordan, err_j)
        push!(n_errs_jordane, err_je)
        push!(n_errs_julia, err_jl)
    end
    
    # Calcular promedios omitiendo fallos (NaN)
    mean_j = let v = filter(!isnan, n_errs_jordan); isempty(v) ? NaN : mean(v); end
    mean_je = let v = filter(!isnan, n_errs_jordane); isempty(v) ? NaN : mean(v); end
    mean_jl = let v = filter(!isnan, n_errs_julia); isempty(v) ? NaN : mean(v); end
    
    push!(errors_jordan_mean, mean_j)
    push!(errors_jordane_mean, mean_je)
    push!(errors_julia_mean, mean_jl)
end

println("\nBenchmark completado. Generando gráfico con CairoMakie...")

# ==============================================================================
# CONFIGURACIÓN Y GENERACIÓN DEL GRÁFICO (CairoMakie)
# ==============================================================================
fig = Figure(size = (1000, 650), fontsize = 14)
ax = Axis(fig[1, 1],
    title = "Precisión Numérica: Gauss-Jordan vs. Julia A \\ b\n(Matrices Mal Condicionadas 'ill(n)', s = ones(n))",
    xlabel = "Tamaño de la matriz (n)",
    ylabel = "Dígitos Decimales Correctos: -log₁₀(||x - s||_∞)",
    xgridcolor = :gray90,
    ygridcolor = :gray90
)

# Definir colores consistentes
c_jordane = :firebrick1
c_jordan = :dodgerblue2
c_julia = :green4

# Dibujar puntos individuales con transparencia para visualizar dispersión
scatter!(ax, scatter_sizes, scatter_jordane, color = (c_jordane, 0.15), markersize = 4)
scatter!(ax, scatter_sizes, scatter_jordan, color = (c_jordan, 0.15), markersize = 4)
scatter!(ax, scatter_sizes, scatter_julia, color = (c_julia, 0.15), markersize = 4)

# Dibujar líneas con los promedios
lines!(ax, sizes, errors_jordane_mean, color = c_jordane, linewidth = 2.5, label = "Gauss-Jordan Pivote Simple (jordane)")
lines!(ax, sizes, errors_jordan_mean, color = c_jordan, linewidth = 2.5, label = "Gauss-Jordan Pivote Parcial (jordan)")
lines!(ax, sizes, errors_julia_mean, color = c_julia, linewidth = 2.5, label = "Julia A \\ b (LU / LAPACK)")

# Leyenda y límites
axislegend(ax, position = :rt, framevisible = true, bgcolor = (:white, 0.85))
ylims!(ax, -2, 17) # El error va de ~0 a 16 dígitos correctos. Agregamos margen inferior.

# Guardar imagen en el directorio local y mostrar mensaje
out_path = joinpath(src_dir, "error_comparison.png")
save(out_path, fig)
println("Gráfico guardado exitosamente en: $out_path")
println("=========================================================")
