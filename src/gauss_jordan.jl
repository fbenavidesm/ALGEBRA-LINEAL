"""
    gauss_jordan(A::AbstractMatrix, b::AbstractVector)

Resuelve el sistema de ecuaciones lineales A * x = b utilizando el método de Gauss-Jordan
con pivoteo parcial. Devuelve el vector solución x.
"""
function gauss_jordan(A::AbstractMatrix, b::AbstractVector)
    n = size(A, 1)
    
    # Validaciones de dimensiones
    if size(A, 2) != n
        error("La matriz A debe ser cuadrada (n x n).")
    end
    if length(b) != n
        error("El vector b debe tener la misma longitud que el número de filas de A ($n).")
    end
    
    # Crear la matriz aumentada [A | b] convirtiendo a Float64 para evitar divisiones enteras
    M = hcat(Float64.(A), Float64.(b))
    
    for k in 1:n
        # Pivoteo parcial: buscar el valor absoluto máximo en la columna k, desde la fila k hasta n
        max_val, pivot_row = findmax(abs.(M[k:n, k]))
        pivot_row += k - 1  # Ajustar índice debido al recorte de filas
        
        # Verificar si la matriz es singular (o extremadamente mal condicionada)
        if abs(M[pivot_row, k]) < 1e-20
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
