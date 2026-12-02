"""
Visualizador 3D de modelos do Blender (.obj + .mtl) em OpenGL 3.3 (core).

Dependências:  pip install pygame PyOpenGL numpy
Uso:           python visualizador_3d.py caminho/do/modelo.obj
               (sem argumento, mostra um cubo de teste)

No Blender: File > Export > Wavefront (.obj)
            marque "Normals", "Materials" e "Triangulated Mesh" (opcional).

Controles
  Botão esquerdo + arrastar : orbitar a câmera
  Botão direito + arrastar  : mover (pan) o ponto de foco
  Roda do mouse / W,S       : zoom
  Setas                     : orbitar pelo teclado
  Q / E                     : diminuir / aumentar FOV
  Z / X                     : aproximar / afastar o near plane
  R                         : resetar câmera
  Espaço                    : liga/desliga rotação automática do modelo
  F                         : liga/desliga wireframe
  T                         : liga/desliga teste de profundidade (para ver o efeito)
  J / L                     : gira a direção da luz
  ESC                       : sair
"""
import math
import os
import sys

import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GL import shaders

# --------------------------------------------------------------------------
# Shaders: aqui acontece a pipeline  model -> world -> view -> clip (MVP)
# --------------------------------------------------------------------------
VERT_SRC = """
#version 330 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec3 aColor;

uniform mat4 uModel;       // modelo  -> mundo
uniform mat4 uView;        // mundo   -> câmera
uniform mat4 uProjection;  // câmera  -> clip (perspectiva)

out vec3 vNormal;
out vec3 vColor;

void main() {
    vec4 worldPos = uModel * vec4(aPos, 1.0);
    // matriz normal: preserva perpendicularidade sob escala não uniforme
    vNormal = mat3(transpose(inverse(uModel))) * aNormal;
    vColor = aColor;
    gl_Position = uProjection * uView * worldPos;
}
"""

FRAG_SRC = """
#version 330 core
in vec3 vNormal;
in vec3 vColor;

uniform vec3 uLightDir;     // direção PARA a luz (espaço do mundo)
uniform vec3 uLightColor;
uniform float uAmbient;

out vec4 FragColor;

void main() {
    vec3 N = normalize(vNormal);
    vec3 L = normalize(uLightDir);
    float diff = max(dot(N, L), 0.0);              // difusa (Lambert)
    vec3 ambient = uAmbient * uLightColor;          // ambiente
    vec3 result = (ambient + diff * uLightColor) * vColor;
    FragColor = vec4(result, 1.0);
}
"""


# --------------------------------------------------------------------------
# Matemática de matrizes (linha-maior; enviadas ao GL com transpose=True)
# --------------------------------------------------------------------------
def perspective(fov_deg, aspect, near, far):
    f = 1.0 / math.tan(math.radians(fov_deg) / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    eye, target, up = (np.array(v, dtype=np.float32) for v in (eye, target, up))
    f = target - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.identity(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -np.dot(s, eye)
    m[1, 3] = -np.dot(u, eye)
    m[2, 3] = np.dot(f, eye)
    return m


def rotation_y(angle_rad):
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    m = np.identity(4, dtype=np.float32)
    m[0, 0], m[0, 2] = c, s
    m[2, 0], m[2, 2] = -s, c
    return m


# --------------------------------------------------------------------------
# Carregador OBJ/MTL (feito à mão, sem bibliotecas de modelo)
# --------------------------------------------------------------------------
def load_mtl(path):
    """Retorna {nome_do_material: (r, g, b)} usando a cor difusa Kd."""
    materials, current = {}, None
    if not os.path.isfile(path):
        return materials
    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "newmtl":
                current = " ".join(parts[1:])
                materials[current] = (0.8, 0.8, 0.8)
            elif parts[0] == "Kd" and current is not None:
                materials[current] = tuple(float(x) for x in parts[1:4])
    return materials


def load_obj(path):
    """
    Lê um .obj e devolve um array float32 (N, 9) com, por vértice:
    posição(3) + normal(3) + cor(3). Triangula polígonos (fan) e calcula
    normais de face caso o arquivo não as tenha.
    """
    positions, normals = [], []
    materials = {}
    current_color = (0.8, 0.8, 0.8)
    out = []
    base_dir = os.path.dirname(os.path.abspath(path))

    def resolve(idx, n):
        i = int(idx)
        return i - 1 if i > 0 else n + i  # índices negativos são relativos

    with open(path, "r", errors="ignore") as fh:
        for line in fh:
            parts = line.split()
            if not parts or parts[0].startswith("#"):
                continue
            key = parts[0]
            if key == "v":
                positions.append([float(x) for x in parts[1:4]])
            elif key == "vn":
                normals.append([float(x) for x in parts[1:4]])
            elif key == "mtllib":
                materials.update(load_mtl(os.path.join(base_dir, " ".join(parts[1:]))))
            elif key == "usemtl":
                current_color = materials.get(" ".join(parts[1:]), (0.8, 0.8, 0.8))
            elif key == "f":
                corners = []
                for tok in parts[1:]:
                    f = tok.split("/")
                    vi = resolve(f[0], len(positions))
                    ni = resolve(f[2], len(normals)) if len(f) > 2 and f[2] else None
                    corners.append((vi, ni))
                for k in range(1, len(corners) - 1):  # triangulação em leque
                    tri = [corners[0], corners[k], corners[k + 1]]
                    p = [np.array(positions[c[0]], dtype=np.float32) for c in tri]
                    face_n = np.cross(p[1] - p[0], p[2] - p[0])
                    length = np.linalg.norm(face_n)
                    face_n = face_n / length if length > 0 else np.array([0, 1, 0], np.float32)
                    for (vi, ni), pos in zip(tri, p):
                        n = normals[ni] if ni is not None else face_n
                        out.append([*pos, *n, *current_color])

    if not out:
        raise ValueError("Nenhuma face encontrada no arquivo OBJ.")

    data = np.array(out, dtype=np.float32)
    # Normaliza: centraliza na origem e escala para caber numa esfera de raio ~1
    pos = data[:, :3]
    center = (pos.max(axis=0) + pos.min(axis=0)) / 2.0
    scale = (pos.max(axis=0) - pos.min(axis=0)).max() / 2.0
    data[:, :3] = (pos - center) / (scale if scale > 0 else 1.0)
    return data


def make_test_cube():
    faces = [  # normal, 4 vértices (anti-horário visto de fora)
        ((0, 0, 1), [(-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], (0.9, 0.3, 0.3)),
        ((0, 0, -1), [(1, -1, -1), (-1, -1, -1), (-1, 1, -1), (1, 1, -1)], (0.3, 0.9, 0.3)),
        ((1, 0, 0), [(1, -1, 1), (1, -1, -1), (1, 1, -1), (1, 1, 1)], (0.3, 0.3, 0.9)),
        ((-1, 0, 0), [(-1, -1, -1), (-1, -1, 1), (-1, 1, 1), (-1, 1, -1)], (0.9, 0.9, 0.3)),
        ((0, 1, 0), [(-1, 1, 1), (1, 1, 1), (1, 1, -1), (-1, 1, -1)], (0.3, 0.9, 0.9)),
        ((0, -1, 0), [(-1, -1, -1), (1, -1, -1), (1, -1, 1), (-1, -1, 1)], (0.9, 0.3, 0.9)),
    ]
    out = []
    for n, v, c in faces:
        for i in (0, 1, 2, 0, 2, 3):
            out.append([*np.array(v[i]) / 1.0, *n, *c])
    data = np.array(out, dtype=np.float32)
    data[:, :3] /= 1.0
    return data


# --------------------------------------------------------------------------
# Câmera orbital
# --------------------------------------------------------------------------
class OrbitCamera:
    def __init__(self):
        self.reset()

    def reset(self):
        self.yaw = math.radians(30)
        self.pitch = math.radians(20)
        self.distance = 4.0
        self.target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.fov = 45.0
        self.near = 0.1
        self.far = 100.0

    def position(self):
        cp = math.cos(self.pitch)
        offset = np.array([
            cp * math.sin(self.yaw),
            math.sin(self.pitch),
            cp * math.cos(self.yaw),
        ], dtype=np.float32)
        return self.target + self.distance * offset

    def view_matrix(self):
        return look_at(self.position(), self.target, (0, 1, 0))

    def projection_matrix(self, aspect):
        return perspective(self.fov, aspect, self.near, self.far)

    def orbit(self, dx, dy):
        self.yaw -= dx * 0.01
        self.pitch = max(math.radians(-89), min(math.radians(89), self.pitch + dy * 0.01))

    def zoom(self, amount):
        self.distance = max(0.5, min(50.0, self.distance * (1.0 - amount * 0.1)))

    def pan(self, dx, dy):
        view = self.view_matrix()
        right, up = view[0, :3], view[1, :3]
        k = self.distance * 0.0015
        self.target += (-dx * right + dy * up) * k


# --------------------------------------------------------------------------
# Aplicação
# --------------------------------------------------------------------------
def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else None

    pygame.init()
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MAJOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_MINOR_VERSION, 3)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_PROFILE_MASK, pygame.GL_CONTEXT_PROFILE_CORE)
    pygame.display.gl_set_attribute(pygame.GL_CONTEXT_FORWARD_COMPATIBLE_FLAG, True)  # macOS
    pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLEBUFFERS, 1)
    pygame.display.gl_set_attribute(pygame.GL_MULTISAMPLESAMPLES, 4)

    width, height = 1024, 720
    pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL | RESIZABLE)
    pygame.display.set_caption("Visualizador 3D")

    # Dados do modelo
    data = load_obj(model_path) if model_path else make_test_cube()
    vertex_count = len(data)
    print(f"Modelo carregado: {vertex_count} vértices ({vertex_count // 3} triângulos)")

    program = shaders.compileProgram(
        shaders.compileShader(VERT_SRC, GL_VERTEX_SHADER),
        shaders.compileShader(FRAG_SRC, GL_FRAGMENT_SHADER),
    )

    vao = glGenVertexArrays(1)
    vbo = glGenBuffers(1)
    glBindVertexArray(vao)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(GL_ARRAY_BUFFER, data.nbytes, data, GL_STATIC_DRAW)
    stride = 9 * 4
    for loc, offset in ((0, 0), (1, 12), (2, 24)):
        glEnableVertexAttribArray(loc)
        glVertexAttribPointer(loc, 3, GL_FLOAT, GL_FALSE, stride, ctypes_offset(offset))
    glBindVertexArray(0)

    uni = {n: glGetUniformLocation(program, n) for n in
           ("uModel", "uView", "uProjection", "uLightDir", "uLightColor", "uAmbient")}

    glEnable(GL_DEPTH_TEST)          # teste Z / depth buffer
    glDepthFunc(GL_LESS)
    glEnable(GL_CULL_FACE)           # descarta faces de trás (antihorário = frente)
    glEnable(GL_MULTISAMPLE)
    glClearColor(0.12, 0.13, 0.16, 1.0)
    glViewport(0, 0, width, height)

    cam = OrbitCamera()
    clock = pygame.time.Clock()
    auto_rotate, wireframe, depth_on = False, False, True
    model_angle = 0.0
    light_angle = math.radians(40)
    dragging_left = dragging_right = False

    running = True
    while running:
        dt = clock.tick(60) / 1000.0

        for event in pygame.event.get():
            if event.type == QUIT:
                running = False
            elif event.type == VIDEORESIZE:
                width, height = max(event.w, 1), max(event.h, 1)
                glViewport(0, 0, width, height)
            elif event.type == KEYDOWN:
                if event.key == K_ESCAPE:
                    running = False
                elif event.key == K_r:
                    cam.reset()
                elif event.key == K_SPACE:
                    auto_rotate = not auto_rotate
                elif event.key == K_f:
                    wireframe = not wireframe
                    glPolygonMode(GL_FRONT_AND_BACK, GL_LINE if wireframe else GL_FILL)
                elif event.key == K_t:
                    depth_on = not depth_on
                    (glEnable if depth_on else glDisable)(GL_DEPTH_TEST)
            elif event.type == MOUSEBUTTONDOWN:
                if event.button == 1:
                    dragging_left = True
                elif event.button == 3:
                    dragging_right = True
            elif event.type == MOUSEBUTTONUP:
                if event.button == 1:
                    dragging_left = False
                elif event.button == 3:
                    dragging_right = False
            elif event.type == MOUSEMOTION:
                dx, dy = event.rel
                if dragging_left:
                    cam.orbit(dx, dy)
                elif dragging_right:
                    cam.pan(dx, dy)
            elif event.type == MOUSEWHEEL:
                cam.zoom(event.y)

        keys = pygame.key.get_pressed()
        if keys[K_LEFT]:
            cam.orbit(-200 * dt, 0)
        if keys[K_RIGHT]:
            cam.orbit(200 * dt, 0)
        if keys[K_UP]:
            cam.orbit(0, 200 * dt)
        if keys[K_DOWN]:
            cam.orbit(0, -200 * dt)
        if keys[K_w]:
            cam.zoom(5 * dt)
        if keys[K_s]:
            cam.zoom(-5 * dt)
        if keys[K_q]:
            cam.fov = max(10.0, cam.fov - 40 * dt)
        if keys[K_e]:
            cam.fov = min(120.0, cam.fov + 40 * dt)
        if keys[K_z]:
            cam.near = max(0.01, cam.near - 2 * dt)
        if keys[K_x]:
            cam.near = min(cam.distance, cam.near + 2 * dt)
        if keys[K_j]:
            light_angle -= 2 * dt
        if keys[K_l]:
            light_angle += 2 * dt
        if auto_rotate:
            model_angle += 0.8 * dt

        # ---- desenho ----
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glUseProgram(program)

        model = rotation_y(model_angle)
        view = cam.view_matrix()
        proj = cam.projection_matrix(width / height)
        light_dir = np.array([math.sin(light_angle), 0.8, math.cos(light_angle)], dtype=np.float32)

        glUniformMatrix4fv(uni["uModel"], 1, GL_TRUE, model)
        glUniformMatrix4fv(uni["uView"], 1, GL_TRUE, view)
        glUniformMatrix4fv(uni["uProjection"], 1, GL_TRUE, proj)
        glUniform3fv(uni["uLightDir"], 1, light_dir)
        glUniform3f(uni["uLightColor"], 1.0, 1.0, 1.0)
        glUniform1f(uni["uAmbient"], 0.25)

        glBindVertexArray(vao)
        glDrawArrays(GL_TRIANGLES, 0, vertex_count)
        glBindVertexArray(0)

        pygame.display.set_caption(
            f"Visualizador 3D | FPS {clock.get_fps():.0f} | FOV {cam.fov:.0f}° | "
            f"near {cam.near:.2f} far {cam.far:.0f} | depth {'ON' if depth_on else 'OFF'}"
        )
        pygame.display.flip()

    pygame.quit()


def ctypes_offset(n):
    import ctypes
    return ctypes.c_void_p(n)


if __name__ == "__main__":
    main()
