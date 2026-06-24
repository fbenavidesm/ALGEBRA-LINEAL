"""
    gauss_jordane(A::AbstractMatrix, b::AbstractVector)

Resuelve el sistema de ecuaciones lineales A * x = b utilizando el método de Gauss-Jordan.
En lugar de pivoteo parcial estándar (que selecciona el elemento de mayor valor absoluto),
este método busca e intercambia con la primera fila que tenga un elemento no nulo en la columna actual.
Devuelve el vector solución x.
"""
function gauss_jordane(A::AbstractMatrix, b::AbstractVector)
    n = size(A, 1)
    
    # Validaciones de dimensiones
    if size(A, 2) != n
        error("La matriz A debe ser cuadrada (n x n).")
    end
    if length(b) != n
        error("El vector b debe tener la misma longitud que el número de filas de A ($n).")
    end
    
    # Crear la matriz aumentada [A | b] convirtiendo a Float64
    M = hcat(Float64.(A), Float64.(b))
    
    for k in 1:n
        # Buscar la primera fila 'i' desde 'k' hasta 'n' con un elemento no nulo en la columna 'k'
        pivot_row = -1
        for i in k:n
            if abs(M[i, k]) > 1e-15
                pivot_row = i
                break
            end
        end
        
        # Si no se encuentra ningún elemento no nulo, la columna es de ceros y la matriz es singular
        if pivot_row == -1
            error("La matriz es singular o numéricamente no invertible en la columna $k.")
        end
        
        # Intercambiar fila k con la fila del pivote si no es la misma
        if pivot_row != k
            temp = M[k, :]
            M[k, :] = M[pivot_row, :]
            M[pivot_row, :] = temp
        end
        
        # Normalizar la fila k dividiendo entre el elemento de la diagonal M[k, k]
        pivot = M[k, k]
        M[k, :] ./= pivot
        
        # Eliminar los elementos de la columna k en todas las demás filas
        for i in 1:n
            if i != k
                factor = M[i, k]
                M[i, :] .-= factor .* M[k, :]
            end
        end
    end
    
    # La solución x está en la última columna de la matriz aumentada reducida
    return M[:, end]
end
