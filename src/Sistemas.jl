module Sistemas

using Revise
# Exportar las funciones para que estén disponibles al cargar el módulo
export ill, gauss_jordan, gauss_jordane, generar_matriz_casi_singular, resolver_cramer, simular_tres_cuerpos, render_scene

# Incluir los archivos que contienen las definiciones de las funciones
includet("ill.jl")
include("gauss_jordan.jl")
include("gauss_jordane.jl")
include("inestabilidad.jl")
includet("tres_cuerpos.jl")
includet("raytracer.jl")

end # module Sistemas
