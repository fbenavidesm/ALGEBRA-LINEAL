ENV["GKSwstype"] = "100"
using Plots
using LinearAlgebra

"""
    simular_tres_cuerpos(; pasos=40000, dt=0.0005, estela_largo=35000, guardar_imagen=true)

Simula la interacción gravitatoria de 3 cuerpos en 2D usando el método de Euler clásico.
Despliega en pantalla el movimiento de los planetas como círculos de diferentes
colores dejando una estela de su recorrido. Opcionalmente guarda la imagen final.
"""
function simular_tres_cuerpos(; pasos=40000, dt=0.0005, estela_largo=35000, guardar_imagen=true, animacion=true, ruta_animacion="tres_cuerpos.mp4")
    # Masas de los tres cuerpos
    m1 = 1.0
    m2 = 1.0
    m3 = 1.0
    
    # Constante de gravitación universal (G=1.0 para escala adimensional)
    G = 1.0
    
    # Posiciones iniciales (vectores en R^2)
    # Configuramos una órbita en forma de "figura de 8" que debido a la
    # inestabilidad intrínseca y al error de truncamiento del método de Euler
    # evoluciona rápidamente hacia el caos gravitacional.
    r1 = [-0.97000436, 0.24308753]
    r2 = [0.97000436, -0.24308753]
    r3 = [0.0, 0.0]
    
    # Velocidades iniciales perturbadas (vectores en R^2)
    # Introducimos una perturbación asimétrica del ~10% para que rompa en caos de inmediato.
    v1 = [0.46620531 * 1.095 , 0.43236573 * 0.895]
    v2 = [0.46620531 * 0.90 , 0.43236573 * 1.10]
    v3 = -(v1 + v2)
    
    # Historiales para graficar las estelas (caminos recorridos)
    hist1 = [copy(r1)]
    hist2 = [copy(r2)]
    hist3 = [copy(r3)]
    
    # Inicializar animación si es requerido
    anim = animacion ? Animation() : nothing
    
    println("Iniciando simulación de 3 cuerpos...")
    if animacion
        println("Se grabará la animación en: $ruta_animacion")
    else
        println("Mostrando en pantalla...")
    end
    
    for paso in 1:pasos
        # 1. Vectores de posición relativa (álgebra vectorial)
        r12 = r2 - r1
        r13 = r3 - r1
        r23 = r3 - r2
        
        # 2. Distancias al cubo (norma euclidiana)
        dist12_3 = norm(r12)^3
        dist13_3 = norm(r13)^3
        dist23_3 = norm(r23)^3
        
        # Evitar división por cero (regularización si los cuerpos colisionan)
        dist12_3 = max(dist12_3, 1e-4)
        dist13_3 = max(dist13_3, 1e-4)
        dist23_3 = max(dist23_3, 1e-4)
        
        # 3. Aceleraciones aplicando la Ley de Gravitación Universal (F = m * a)
        a1 = G * (m2 * r12 / dist12_3 + m3 * r13 / dist13_3)
        a2 = G * (m1 * (-r12) / dist12_3 + m3 * r23 / dist23_3)
        a3 = G * (m1 * (-r13) / dist13_3 + m2 * (-r23) / dist23_3)
        
        # 4. Integración numérica por el Método de Euler clásico
        # r(t + dt) = r(t) + v(t) * dt
        # v(t + dt) = v(t) + a(t) * dt
        r1 += v1 * dt
        r2 += v2 * dt
        r3 += v3 * dt
        
        v1 += a1 * dt
        v2 += a2 * dt
        v3 += a3 * dt
        
        # Almacenar en el historial
        push!(hist1, copy(r1))
        push!(hist2, copy(r2))
        push!(hist3, copy(r3))
        
        # Mantener solo el largo de la estela indicado
        if length(hist1) > estela_largo
            popfirst!(hist1)
            popfirst!(hist2)
            popfirst!(hist3)
        end
        
        # Actualizar gráfico o grabar frame cada 50 pasos
        if paso % 50 == 0
            x1 = [pt[1] for pt in hist1]
            y1 = [pt[2] for pt in hist1]
            x2 = [pt[1] for pt in hist2]
            y2 = [pt[2] for pt in hist2]
            x3 = [pt[1] for pt in hist3]
            y3 = [pt[2] for pt in hist3]
            
            # Crear un gráfico nuevo para evitar acumulación de series antiguas
            p_frame = plot(
                xlims=(-2.0, 2.0),
                ylims=(-2.0, 2.0),
                aspect_ratio=:equal,
                legend=false,
                title="Simulación Caótica de 3 Cuerpos (Euler, dt = $dt)",
                xlabel="X",
                ylabel="Y",
                bg=:white,
                fg=:black,
                grid=true,
                gridcolor=:lightgray,
                size=(1200, 1200),
                dpi=150
            )
            
            # Dibujar estelas de cada planeta
            plot!(p_frame, x1, y1, color=:tomato, alpha=0.6, linewidth=2.5)
            plot!(p_frame, x2, y2, color=:deepskyblue, alpha=0.6, linewidth=2.5)
            plot!(p_frame, x3, y3, color=:lime, alpha=0.6, linewidth=2.5)
            
            # Dibujar planetas actuales como círculos de colores
            scatter!(p_frame, [r1[1]], [r1[2]], color=:tomato, markersize=12, markerstrokewidth=0)
            scatter!(p_frame, [r2[1]], [r2[2]], color=:deepskyblue, markersize=12, markerstrokewidth=0)
            scatter!(p_frame, [r3[1]], [r3[2]], color=:lime, markersize=12, markerstrokewidth=0)
            
            if animacion
                frame(anim, p_frame)
            else
                display(p_frame)
                sleep(0.001)
            end
        end
    end
    
    # Guardar animación si se activó
    if animacion
        println("Guardando animación en $ruta_animacion...")
        if endswith(lowercase(ruta_animacion), ".mp4")
            mp4(anim, ruta_animacion, fps=30)
        else
            gif(anim, ruta_animacion, fps=30)
        end
        println("Animación guardada con éxito.")
    end
    
    # Guardar imagen final del caos resultante
    if guardar_imagen
        x1 = [pt[1] for pt in hist1]
        y1 = [pt[2] for pt in hist1]
        x2 = [pt[1] for pt in hist2]
        y2 = [pt[2] for pt in hist2]
        x3 = [pt[1] for pt in hist3]
        y3 = [pt[2] for pt in hist3]
        
        p_final = plot(
            aspect_ratio=:equal,
            legend=false,
            title="Órbita Caótica Resultante",
            bg=:white, fg=:black,
            grid=true, gridcolor=:lightgray
        )
        plot!(p_final, x1, y1, color=:tomato, linewidth=1.5)
        plot!(p_final, x2, y2, color=:deepskyblue, linewidth=1.5)
        plot!(p_final, x3, y3, color=:lime, linewidth=1.5)
        scatter!(p_final, [r1[1]], [r1[2]], color=:tomato, markersize=8)
        scatter!(p_final, [r2[1]], [r2[2]], color=:deepskyblue, markersize=8)
        scatter!(p_final, [r3[1]], [r3[2]], color=:lime, markersize=8)
        
        savefig(p_final, "tres_cuerpos.png")
        println("Simulación completada. Imagen final guardada como 'tres_cuerpos.png'")
    end
end

# Ejecutar automáticamente al correr el script directamente
if abspath(PROGRAM_FILE) == @__FILE__
    simular_tres_cuerpos(pasos=100000, estela_largo=100000, animacion=true, ruta_animacion="tres_cuerpos.mp4")
end
