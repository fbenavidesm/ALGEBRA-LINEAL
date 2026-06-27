using Plots
using LinearAlgebra

# Estructuras básicas para el Ray-Tracer
struct Ray
    origin::Vector{Float64}
    direction::Vector{Float64} # Debe estar normalizado
end

abstract type Object end

# Intersección por defecto para el tipo abstracto
function intersect(ray::Ray, obj::Object)
    return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
end

struct Sphere <: Object
    center::Vector{Float64}
    radius::Float64
    color::RGB{Float64}
    specular::Float64 # Coeficiente especular ks
    shininess::Float64 # Exponente de brillo alpha
end

struct Square <: Object
    center::Vector{Float64}
    u::Vector{Float64} # Vector director ortogonal 1 (define escala física y orientación)
    v::Vector{Float64} # Vector director ortogonal 2 (define escala física y orientación)
    normal::Vector{Float64} # Normal de la cara (normalizado)
    color::RGB{Float64}
    specular::Float64
    shininess::Float64
end

struct Light
    position::Vector{Float64}
    color::RGB{Float64}
    intensity::Float64
end

# Intersección Rayo-Esfera utilizando álgebra vectorial (discriminante cuadrático)
# Resuelve: ||o + t*d - c||^2 = R^2 -> t^2 + 2*t*(w.d) + ||w||^2 - R^2 = 0, con w = o - c
# Devuelve: (t, normal, p_hit)
function intersect(ray::Ray, sphere::Sphere)
    w = ray.origin - sphere.center
    a = 1.0 # Como ray.direction está normalizado, dot(d, d) = 1
    b = 2.0 * dot(w, ray.direction)
    c = dot(w, w) - sphere.radius^2
    
    discriminant = b^2 - 4.0 * a * c
    if discriminant < 0.0
        return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0] # El rayo no interseca la esfera
    end
    
    t1 = (-b - sqrt(discriminant)) / 2.0
    t2 = (-b + sqrt(discriminant)) / 2.0
    
    t = -1.0
    if t1 > 1e-4
        t = t1
    elseif t2 > 1e-4
        t = t2
    end
    
    if t > 0.0
        p_hit = ray.origin + t * ray.direction
        normal = normalize(p_hit - sphere.center)
        return t, normal, p_hit
    end
    return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
end

# Intersección Rayo-Cuadrado empleando álgebra vectorial
# 1. Encuentra la intersección del rayo con el plano infinito que contiene al cuadrado.
# 2. Proyecta el punto de intersección en los ejes locales u y v para validar si cae dentro de [-1, 1].
# Devuelve: (t, normal, p_hit)
function intersect(ray::Ray, sq::Square)
    denom = dot(ray.direction, sq.normal)
    if abs(denom) < 1e-6
        return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0] # Rayo paralelo al plano del cuadrado
    end
    
    t = dot(sq.center - ray.origin, sq.normal) / denom
    if t < 1e-4
        return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0] # La intersección ocurre detrás de la cámara (t < 0)
    end
    
    # Punto de intersección con el plano
    p_int = ray.origin + t * ray.direction
    w_p = p_int - sq.center
    
    # Proyección ortogonal normalizada sobre los vectores directores u y v:
    # u_proj = (w_p . u) / ||u||^2
    # v_proj = (w_p . v) / ||v||^2
    u_proj = dot(w_p, sq.u) / dot(sq.u, sq.u)
    v_proj = dot(w_p, sq.v) / dot(sq.v, sq.v)
    
    # Si la proyección en ambos ejes locales cae dentro del rango [-1, 1],
    # el punto de intersección yace dentro de los límites del cuadrado físico.
    if abs(u_proj) <= 1.0 && abs(v_proj) <= 1.0
        normal = sq.normal
        # Asegurar que la normal apunte hacia el lado incidente del rayo
        if dot(ray.direction, normal) > 0.0
            normal = -normal
        end
        return t, normal, p_int
    end
    
    return -1.0, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
end

# Genera las 6 caras de una caja tridimensional (cada cara es un Square)
# a partir de su centro, dimensiones en x, y, z, rotaciones y propiedades ópticas.
function create_box(center::Vector{Float64}, size_xyz::Vector{Float64}, theta_y::Float64, theta_x::Float64, color::RGB{Float64}, spec::Float64, shininess::Float64)
    # Ejes locales base en R^3
    ax = [1.0, 0.0, 0.0]
    ay = [0.0, 1.0, 0.0]
    az = [0.0, 0.0, 1.0]
    
    # Matriz de rotación en el eje Y (giro horizontal)
    ry = [cos(theta_y) 0.0 sin(theta_y);
          0.0          1.0          0.0;
          -sin(theta_y) 0.0 cos(theta_y)]
          
    # Matriz de rotación en el eje X (inclinación vertical)
    rx = [1.0          0.0          0.0;
          0.0 cos(theta_x) -sin(theta_x);
          0.0 sin(theta_x)  cos(theta_x)]
          
    # Matriz de rotación tridimensional combinada
    R = ry * rx
    
    # Ejes locales rotados y escalados por la mitad de la dimensión correspondiente (semi-lados)
    hx, hy, hz = size_xyz ./ 2.0
    dx = R * ax * hx
    dy = R * ay * hy
    dz = R * az * hz
    
    faces = Square[]
    
    # 1. Cara Frontal (+dz)
    n_front = normalize(dz)
    push!(faces, Square(center + dz, dx, dy, n_front, color, spec, shininess))
    
    # 2. Cara Trasera (-dz)
    n_back = -n_front
    push!(faces, Square(center - dz, -dx, dy, n_back, color, spec, shininess))
    
    # 3. Cara Derecha (+dx)
    n_right = normalize(dx)
    push!(faces, Square(center + dx, -dz, dy, n_right, color, spec, shininess))
    
    # 4. Cara Izquierda (-dx)
    n_left = -n_right
    push!(faces, Square(center - dx, dz, dy, n_left, color, spec, shininess))
    
    # 5. Cara Superior (+dy)
    n_top = normalize(dy)
    push!(faces, Square(center + dy, dx, dz, n_top, color, spec, shininess))
    
    # 6. Cara Inferior (-dy)
    n_bottom = -n_top
    push!(faces, Square(center - dy, dx, -dz, n_bottom, color, spec, shininess))
    
    return faces
end

# Estructura Box que representa un cubo tridimensional como un único objeto
struct Box <: Object
    center::Vector{Float64}
    side::Float64
    color::RGB{Float64}
    specular::Float64
    shininess::Float64
    faces::Vector{Square}
    
    # Constructor que genera automáticamente las 6 caras
    function Box(center::Vector{Float64}, side::Float64, color::RGB{Float64}, specular::Float64, shininess::Float64)
        faces = create_box(center, [side, side, side], pi/5, pi/10, color, specular, shininess)
        new(center, side, color, specular, shininess, faces)
    end
end

# Intersección Rayo-Caja
function intersect(ray::Ray, box::Box)
    t_min = -1.0
    normal_hit = [0.0, 0.0, 0.0]
    p_hit = [0.0, 0.0, 0.0]
    
    for face in box.faces
        t, normal, p_int = intersect(ray, face)
        if t > 0.0 && (t_min < 0.0 || t < t_min)
            t_min = t
            normal_hit = normal
            p_hit = p_int
        end
    end
    return t_min, normal_hit, p_hit
end

# Función para definir la escena (objetos y luces)
function define_scene()
    # Definicion de los objetos en la escena (esferas mas separadas entre si)
    s1 = Sphere([0.0, -0.4, 0.4], 0.6, RGB(0.2, 0.7, 0.9), 0.6, 50.0)       # Cian/Azul (centro)
    s2 = Sphere([-2.2, -0.5, 0.1], 0.5, RGB(0.9, 0.3, 0.3), 0.5, 40.0)      # Rojo (extremo izquierdo)
    s3 = Sphere([2.2, -0.6, 0.0], 0.4, RGB(0.2, 0.8, 0.4), 0.5, 30.0)       # Verde (extremo derecho)
    s4 = Sphere([1.1, -0.7, 0.9], 0.3, RGB(0.9, 0.45, 0.1), 0.5, 35.0)      # Naranja (delante derecha)
    s5 = Sphere([-1.1, -0.75, 0.8], 0.25, RGB(0.7, 0.15, 0.55), 0.5, 30.0)  # Magenta/Purpura (delante izquierda)
    
    # Definicion de la mesa gris (un gran cuadrado horizontal)
    floor_sq = Square([0.0, -1.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 4.0], [0.0, 1.0, 0.0], RGB(0.85, 0.85, 0.85), 0.1, 10.0)
    
    # Definicion de la gran esfera de fondo (reemplaza a la pared de fondo, color blanco)
    back_sphere = Sphere([0.0, 1.5, -5.0], 5.0, RGB(1.0, 1.0, 1.0), 0.1, 10.0)
    
    # Generar la caja tridimensional (cubo dorado) como un objeto único
    box_center = [0.0, 0.7, 0.95]
    box = Box(box_center, 0.45, RGB(0.9, 0.7, 0.15), 0.4, 30.0)
    
    # Agrupar todos los objetos en una coleccion polimorfica de tipo Object
    objects = Object[s1, s2, s3, s4, s5, floor_sq, back_sphere, box]
    
    # Tres fuentes de luz puntuales para generar una iluminacion compleja y multiples sombras
    lights = [
        Light([-8.0, 10.0, 5.0], RGB(1.0, 1.0, 1.0), 0.45),   # Foco izquierdo
        Light([8.0, 10.0, 5.0], RGB(1.0, 1.0, 1.0), 0.45),    # Foco derecho
        Light([0.0, 12.0, 7.0], RGB(1.0, 1.0, 1.0), 0.55)     # Foco central superior
    ]
    
    return objects, lights
end

# Función principal para renderizar la escena en 3D
# Recibe la lista de objetos y de luces, manteniendo la independencia entre la definición y el algoritmo
function render_scene(objects::Vector{Object}, lights::Vector{Light})
    # Definición de la cámara con ángulo e inclinación para ver mejor las sombras
    camera_origin = [0.1, 1.5, 3.2]
    look_at = [0.1, -0.2, 0.0]
    
    # Base ortonormal de la cámara (para apuntar en la dirección look_at)
    forward = normalize(look_at - camera_origin)
    right = normalize(cross(forward, [0.0, 1.0, 0.0]))
    up = cross(right, forward)
    
    # Resolucion de la imagen de salida (alta definicion)
    width, height = 1600, 1600
    
    # Luz ambiental de relleno
    ambient_color = RGB(0.12, 0.12, 0.15)
    
    # Matriz para almacenar los colores de los pixeles
    img = Matrix{RGB{Float64}}(undef, height, width)
    
    # Rango de coordenadas de la pantalla virtual (ajustado para dar cabida a los objetos mas separados)
    x_range = range(-1.8, 1.8, length=width)
    y_range = range(1.8, -1.8, length=height) # Invertido para que +Y apunte hacia arriba
    
    println("Iniciando renderizado de la escena 3D por trazado de rayos...")
    for i in 1:height
        y = y_range[i]
        for j in 1:width
            x = x_range[j]
            
            # Generar rayo primario usando la base ortonormal de la cámara
            focal_length = 2.0
            ray_dir = normalize(forward * focal_length + right * x + up * y)
            ray = Ray(camera_origin, ray_dir)
            
            # Determinar la intersección más cercana (Buffer de profundidad manual)
            hit_obj = nothing
            t_min = Inf
            normal_hit = [0.0, 0.0, 0.0]
            p_hit = [0.0, 0.0, 0.0]
            
            # Evaluar todos los objetos en una sola pasada (Polimorfismo)
            for obj in objects
                t, normal, p_int = intersect(ray, obj)
                if t > 0.0 && t < t_min
                    t_min = t
                    hit_obj = obj
                    normal_hit = normal
                    p_hit = p_int
                end
            end
            
            # Color de fondo si el rayo se pierde en el infinito (fondo blanco)
            if hit_obj === nothing
                img[i, j] = RGB(1.0, 1.0, 1.0)
                continue
            end
            
            # Obtener las propiedades del objeto impactado
            obj_color = hit_obj.color
            spec_coef = hit_obj.specular
            shininess = hit_obj.shininess
            
            # Iniciar cálculo del Modelo de Iluminación de Phong
            # 1. Componente Ambiental
            pixel_color = RGB(ambient_color.r * obj_color.r, ambient_color.g * obj_color.g, ambient_color.b * obj_color.b)
            
            # Vector de vista apuntando hacia la cámara
            v_view = -ray.direction
            
            # Iterar sobre las 3 luces puntuales
            for light in lights
                # Vector de dirección hacia la luz desde el punto de impacto
                l_dir = normalize(light.position - p_hit)
                
                # Lanzar un rayo de sombra secundario para calcular oclusión
                # Desplazamos el origen sobre la normal para evitar autointersección por error numérico
                shadow_origin = p_hit + 1e-4 * normal_hit
                shadow_ray = Ray(shadow_origin, l_dir)
                dist_to_light = norm(light.position - p_hit)
                
                in_shadow = false
                
                # Comprobar si el rayo de sombra choca con algún objeto antes de llegar al foco
                for obj in objects
                    if obj === hit_obj
                        continue # Evitar autointersección con la propia superficie plana
                    end
                    t_sh, _, _ = intersect(shadow_ray, obj)
                    if t_sh > 0.0 && t_sh < dist_to_light
                        in_shadow = true
                        break
                    end
                end
                
                # Si el punto no está ocluido por ningún obstáculo para esta luz, se suma su iluminación
                if !in_shadow
                    # 2. Componente Difusa (Lambertiana): proporcional a cos(theta) = dot(n, l)
                    ndotl = dot(normal_hit, l_dir)
                    if ndotl > 0.0
                        diffuse_factor = ndotl * light.intensity
                        diffuse = RGB(diffuse_factor * obj_color.r * light.color.r, 
                                      diffuse_factor * obj_color.g * light.color.g, 
                                      diffuse_factor * obj_color.b * light.color.b)
                        pixel_color += diffuse
                        
                        # 3. Componente Especular (Phong): proporcional a cos(phi)^alpha
                        # Vector de reflexión perfecta de la luz: r = 2*(n . l)*n - l
                        r_refl = 2.0 * dot(normal_hit, l_dir) * normal_hit - l_dir
                        rdotv = dot(r_refl, v_view)
                        if rdotv > 0.0
                            spec_factor = (rdotv^shininess) * spec_coef * light.intensity
                            specular = RGB(spec_factor * light.color.r, 
                                           spec_factor * light.color.g, 
                                           spec_factor * light.color.b)
                            pixel_color += specular
                        end
                    end
                end
            end
            
            # Limitar los valores de color al rango [0, 1] y guardar en la imagen
            img[i, j] = RGB(clamp(pixel_color.r, 0.0, 1.0),
                            clamp(pixel_color.g, 0.0, 1.0),
                            clamp(pixel_color.b, 0.0, 1.0))
        end
    end
    
    # Crear plot de la imagen sin ejes ni bordes y guardar en disco con la resolución configurada
    p = plot(img, ticks=false, ratio=1, border=:none, size=(width, height))
    savefig(p, "raytracer.png")
    println("Renderizado completado con éxito. Escena guardada como 'raytracer.png'")
end

function execute()
    objects, lights = define_scene()
    render_scene(objects, lights)
end


# Ejecutar automáticamente al correr el script directamente
if abspath(PROGRAM_FILE) == @__FILE__
    objects, lights = define_scene()
    render_scene(objects, lights)
end
