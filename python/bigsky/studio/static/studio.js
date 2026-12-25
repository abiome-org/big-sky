// Big Sky viewer. Plain modules, no build step and no dependencies.

const $ = (selector) => document.querySelector(selector);

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
}

const CHANNELS = [
  ["beauty", "Beauty"], ["orbital_rgb", "Orbital"], ["orbital_cir", "Orbital CIR"], ["orbital_ndvi", "Orbital NDVI"],
  ["orbital_thermal", "Orbital thermal"], ["orbital_flow", "Orbital flow"], ["oblique", "Oblique"],
  ["oblique_thermal", "Oblique thermal"], ["oblique_cir", "Oblique CIR"], ["oblique_flow", "Oblique flow"],
  ["street", "Street"], ["street_thermal", "Street thermal"], ["street_cir", "Street CIR"],
  ["street_flow", "Street flow"], ["satellite", "Satellite"], ["nir", "NIR 850"], ["cir", "CIR"], ["ndvi", "NDVI"],
  ["thermal", "Thermal"], ["albedo", "Albedo"], ["normal", "Normal"], ["depth", "Depth"],
  ["semantic", "Semantic"], ["instance", "Instance"], ["flow", "Flow"],
];
// Channels whose raw values are kelvin or pixel motion.
const THERMAL = new Set(["thermal", "orbital_thermal", "oblique_thermal", "street_thermal"]);
const FLOW = new Set(["flow", "orbital_flow", "oblique_flow", "street_flow"]);
const CHANNEL_LABEL = Object.fromEntries(CHANNELS);
const KINDS = [
  ["sequence", "Sequences"], ["gallery", "Renders"], ["bridge", "Blender bridges"], ["tile", "Tiles"],
  ["asset", "Assets"], ["layer", "Sculpt layers"],
];
const MODE_LABEL = { image: "Image", compare: "Compare", sequence: "Sequence", orbit: "3D" };
const QUALITY = { draft: { side: 640, spp: 8 }, final: { side: 1280, spp: 64 } };

// Network ------------------------------------------------------------------

async function api(path, body) {
  const init = body
    ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }
    : {};
  const response = await fetch(path, init);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}

async function runJob(path, body) {
  const { job } = await api(path, body);
  for (;;) {
    const status = await api(`/api/jobs/${job}`);
    if (status.state === "done") return status;
    if (status.state === "failed") throw new Error(status.error);
    await new Promise((resolve) => setTimeout(resolve, 300));
  }
}

const imageCache = new Map();
function loadImage(url) {
  if (!imageCache.has(url)) {
    imageCache.set(url, new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => {
        imageCache.delete(url);
        reject(new Error(`Cannot load ${url}`));
      };
      image.src = url;
    }));
  }
  return imageCache.get(url);
}

const floatCache = new Map();
function loadFloats(url) {
  if (!floatCache.has(url)) {
    floatCache.set(url, fetch(url).then((r) => r.arrayBuffer()).then((b) => new Float32Array(b)));
  }
  return floatCache.get(url);
}

const pixelCache = new WeakMap();
function pixelsOf(image) {
  if (!pixelCache.has(image)) {
    const canvas = el("canvas", { width: image.naturalWidth, height: image.naturalHeight });
    const context = canvas.getContext("2d", { willReadFrequently: true });
    context.drawImage(image, 0, 0);
    pixelCache.set(image, context.getImageData(0, 0, canvas.width, canvas.height).data);
  }
  return pixelCache.get(image);
}

// Image stage: zoom, pan, wipe and pixel readout ---------------------------------

class ImageView {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.a = this.b = null;
    this.split = 0.5;
    this.scale = 1;
    this.x = this.y = 0;
    this.fitted = true;
    this.onHover = null;
    this.drag = null;
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", (e) => this.up(e));
    canvas.addEventListener("pointercancel", (e) => this.up(e));
    canvas.addEventListener("pointerleave", () => this.onHover?.(null));
    canvas.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    canvas.addEventListener("dblclick", () => { this.fit(); this.draw(); });
  }

  get ratio() { return window.devicePixelRatio || 1; }

  resize() {
    const box = this.canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    this.canvas.width = Math.round(box.width * this.ratio);
    this.canvas.height = Math.round(box.height * this.ratio);
    if (this.fitted) this.fit();
    this.draw();
  }

  show(a, b = null) {
    const resized = !this.a || a.naturalWidth !== this.a.naturalWidth || a.naturalHeight !== this.a.naturalHeight;
    this.a = a;
    this.b = b;
    if (resized || this.fitted) this.fit();
    this.draw();
  }

  clear() {
    this.a = this.b = null;
    this.draw();
  }

  fit() {
    if (!this.a) return;
    const { width, height } = this.canvas;
    this.scale = Math.min(width / this.a.naturalWidth, height / this.a.naturalHeight);
    this.x = (width - this.a.naturalWidth * this.scale) / 2;
    this.y = (height - this.a.naturalHeight * this.scale) / 2;
    this.fitted = true;
  }

  draw() {
    const { context: c, canvas } = this;
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.clearRect(0, 0, canvas.width, canvas.height);
    if (!this.a) return;
    // Past 2x, show individual pixels so samples can be inspected.
    c.imageSmoothingEnabled = this.scale < 2;
    const w = this.a.naturalWidth, h = this.a.naturalHeight;
    c.setTransform(this.scale, 0, 0, this.scale, this.x, this.y);
    c.drawImage(this.a, 0, 0, w, h);
    if (!this.b) return;
    const edge = this.split * canvas.width;
    c.save();
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.beginPath();
    c.rect(edge, 0, canvas.width - edge, canvas.height);
    c.clip();
    c.setTransform(this.scale, 0, 0, this.scale, this.x, this.y);
    c.drawImage(this.b, 0, 0, w, h);
    c.restore();
    c.setTransform(1, 0, 0, 1, 0, 0);
    c.fillStyle = "rgba(255,255,255,.75)";
    c.fillRect(Math.round(edge) - this.ratio / 2, 0, this.ratio, canvas.height);
    c.beginPath();
    c.arc(edge, canvas.height / 2, 9 * this.ratio, 0, Math.PI * 2);
    c.fillStyle = "rgba(13,14,16,.85)";
    c.fill();
    c.strokeStyle = "rgba(255,255,255,.75)";
    c.lineWidth = this.ratio;
    c.stroke();
  }

  local(event) {
    const box = this.canvas.getBoundingClientRect();
    return [(event.clientX - box.left) * this.ratio, (event.clientY - box.top) * this.ratio];
  }

  nearWipe(px) { return this.b && Math.abs(px - this.split * this.canvas.width) < 12 * this.ratio; }

  down(event) {
    if (!this.a || event.button !== 0) return;
    const [px, py] = this.local(event);
    this.canvas.setPointerCapture(event.pointerId);
    this.drag = this.nearWipe(px) ? { wipe: true } : { px, py, x: this.x, y: this.y };
    this.canvas.classList.toggle("dragging", !this.drag.wipe);
  }

  move(event) {
    const [px, py] = this.local(event);
    if (this.drag?.wipe) {
      this.split = Math.min(1, Math.max(0, px / this.canvas.width));
      this.draw();
    } else if (this.drag) {
      this.x = this.drag.x + px - this.drag.px;
      this.y = this.drag.y + py - this.drag.py;
      this.fitted = false;
      this.draw();
    }
    this.canvas.classList.toggle("wipe", !this.drag && Boolean(this.nearWipe(px)));
    if (!this.a || !this.onHover) return;
    const ix = Math.floor((px - this.x) / this.scale), iy = Math.floor((py - this.y) / this.scale);
    const inside = ix >= 0 && iy >= 0 && ix < this.a.naturalWidth && iy < this.a.naturalHeight;
    this.onHover(inside ? { x: ix, y: iy, side: this.b && px > this.split * this.canvas.width ? "b" : "a" } : null);
  }

  up(event) {
    if (this.drag) this.canvas.releasePointerCapture?.(event.pointerId);
    this.drag = null;
    this.canvas.classList.remove("dragging");
  }

  wheel(event) {
    if (!this.a) return;
    event.preventDefault();
    const [px, py] = this.local(event);
    const factor = Math.exp(-event.deltaY * 0.0015);
    const scale = Math.min(64, Math.max(0.02, this.scale * factor));
    this.x = px - (px - this.x) * (scale / this.scale);
    this.y = py - (py - this.y) * (scale / this.scale);
    this.scale = scale;
    this.fitted = false;
    this.draw();
  }
}

// 3D stage: GLB parsing and an orbit camera ----------------------------------------

const mat4 = {
  multiply(a, b) {
    const out = new Float64Array(16);
    for (let c = 0; c < 4; c++)
      for (let r = 0; r < 4; r++)
        out[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return out;
  },
  identity() { return Float64Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]); },
  compose(t = [0, 0, 0], q = [0, 0, 0, 1], s = [1, 1, 1]) {
    const [x, y, z, w] = q;
    return Float64Array.from([
      (1 - 2 * (y * y + z * z)) * s[0], 2 * (x * y + w * z) * s[0], 2 * (x * z - w * y) * s[0], 0,
      2 * (x * y - w * z) * s[1], (1 - 2 * (x * x + z * z)) * s[1], 2 * (y * z + w * x) * s[1], 0,
      2 * (x * z + w * y) * s[2], 2 * (y * z - w * x) * s[2], (1 - 2 * (x * x + y * y)) * s[2], 0,
      t[0], t[1], t[2], 1,
    ]);
  },
  perspective(fovy, aspect, near, far) {
    const f = 1 / Math.tan(fovy / 2);
    return Float32Array.from([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) / (near - far), -1,
      0, 0, (2 * far * near) / (near - far), 0]);
  },
  lookAt(eye, target, up) {
    const z = normalize(sub(eye, target)), x = normalize(cross(up, z)), y = cross(z, x);
    return Float32Array.from([x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0,
      -dot(x, eye), -dot(y, eye), -dot(z, eye), 1]);
  },
};
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const scaled = (a, s) => [a[0] * s, a[1] * s, a[2] * s];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const normalize = (a) => scaled(a, 1 / (Math.hypot(...a) || 1));

// glTF is Y-up; Big Sky is Z-up: (x, y, z) -> (x, -z, y).
const Z_UP = Float64Array.from([1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1]);

// Reads a GLB as Z-up, recentred parts: a triangle primitive each, with a matrix for every place it stands.
function parseGLB(buffer) {
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x46546c67) throw new Error("Not a GLB file");
  const jsonLength = view.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 20, jsonLength)));
  const binStart = 20 + jsonLength + 8;
  const sizes = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
  const types = { 5126: Float32Array, 5125: Uint32Array, 5123: Uint16Array, 5121: Uint8Array };
  const arrays = gltf.accessors.map((a) => {
    const bv = gltf.bufferViews[a.bufferView], size = sizes[a.type];
    const Type = types[a.componentType];
    const start = binStart + (bv.byteOffset || 0) + (a.byteOffset || 0);
    const stride = bv.byteStride || 0;
    if (!stride || stride === size * Type.BYTES_PER_ELEMENT) return new Type(buffer, start, a.count * size);
    const out = new Type(a.count * size), step = stride / Type.BYTES_PER_ELEMENT;
    const source = new Type(buffer, start, Math.ceil((a.count - 1) * step + size));
    for (let i = 0; i < a.count; i++) for (let k = 0; k < size; k++) out[i * size + k] = source[i * step + k];
    return out;
  });
  const meshes = gltf.meshes.map(({ primitives }) => ({
    primitives: primitives.filter((p) => (p.mode ?? 4) === 4 && p.attributes.POSITION !== undefined),
    placements: [],
  }));
  const walk = (index, parent) => {
    const node = gltf.nodes[index];
    const local = node.matrix ? Float64Array.from(node.matrix) : mat4.compose(node.translation, node.rotation, node.scale);
    const world = mat4.multiply(parent, local);
    if (node.mesh !== undefined) meshes[node.mesh].placements.push(world);
    for (const child of node.children || []) walk(child, world);
  };
  const scene = gltf.scenes?.[gltf.scene ?? 0];
  for (const root of scene ? scene.nodes : gltf.nodes.map((_, i) => i)) walk(root, Z_UP);

  const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
  for (const { primitives, placements } of meshes) {
    for (const index of new Set(primitives.map((p) => p.attributes.POSITION))) {
      for (const matrix of placements) expandBounds(min, max, gltf.accessors[index], arrays[index], matrix);
    }
  }
  const origin = scaled(add(min, max), 0.5);

  const parts = meshes.flatMap(({ primitives, placements }) => {
    const matrices = new Float32Array(placements.length * 16);
    placements.forEach((m, i) => {
      matrices.set(m, i * 16);
      matrices.set(sub(m.subarray(12), origin), i * 16 + 12);
    });
    return primitives.map((primitive) => {
      const positions = arrays[primitive.attributes.POSITION], smooth = primitive.attributes.NORMAL !== undefined;
      const triangles = primitive.indices !== undefined ? new Uint32Array(arrays[primitive.indices])
        : Uint32Array.from({ length: positions.length / 3 }, (_, i) => i);
      const normals = smooth ? arrays[primitive.attributes.NORMAL] : faceNormals(positions, triangles);
      const material = gltf.materials?.[primitive.material]?.pbrMetallicRoughness?.baseColorFactor || [0.6, 0.6, 0.6, 1];
      const color = material.slice(0, 3).map((c) => Math.round(Math.min(1, Math.max(0, c)) * 255) / 255);
      return { positions, normals, smooth, triangles, matrices, color };
    });
  });
  return { parts, origin, extent: sub(max, min) };
}

// Grows the bounds to hold one placed copy of the positions. For most copies of a leaf the transformed box already
// lies inside, which saves visiting every vertex of a tree.
function expandBounds(min, max, box, positions, m) {
  const inside = [0, 1, 2].every((k) => {
    let low = m[12 + k], high = low;
    for (let c = 0; c < 3; c++) {
      const a = m[c * 4 + k] * box.min[c], b = m[c * 4 + k] * box.max[c];
      low += Math.min(a, b);
      high += Math.max(a, b);
    }
    return low >= min[k] && high <= max[k];
  });
  if (inside) return;
  for (let i = 0; i < positions.length; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    for (let k = 0; k < 3; k++) {
      const v = m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
}

function faceNormals(positions, triangles) {
  const normals = new Float32Array(positions.length);
  for (let i = 0; i < triangles.length; i += 3) {
    const [a, b, c] = [triangles[i] * 3, triangles[i + 1] * 3, triangles[i + 2] * 3];
    const e1 = [positions[b] - positions[a], positions[b + 1] - positions[a + 1], positions[b + 2] - positions[a + 2]];
    const e2 = [positions[c] - positions[a], positions[c + 1] - positions[a + 1], positions[c + 2] - positions[a + 2]];
    const face = cross(e1, e2);
    for (const k of [a, b, c]) { normals[k] += face[0]; normals[k + 1] += face[1]; normals[k + 2] += face[2]; }
  }
  return normals;
}

const VERTEX_SHADER = `#version 300 es
in vec3 position; in vec3 normal; in mat4 placement;
uniform mat4 view_projection; uniform vec3 color; uniform bool smooth_normals;
out vec3 v_normal; out vec3 v_color; out vec3 v_position;
void main() {
  mat3 m = mat3(placement);
  // Stored normals turn with their placement. Face normals must stay square to the placed triangles.
  v_normal = smooth_normals ? normalize(m * normal)
    : mat3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * normal;
  v_color = color;
  v_position = (placement * vec4(position, 1.0)).xyz;
  gl_Position = view_projection * vec4(v_position, 1.0);
}`;
const FRAGMENT_SHADER = `#version 300 es
precision highp float;
in vec3 v_normal; in vec3 v_color; in vec3 v_position;
uniform vec3 sun; uniform vec3 eye; uniform float haze;
out vec4 color;
void main() {
  vec3 n = normalize(v_normal);
  if (!gl_FrontFacing) n = -n;
  float direct = max(dot(n, sun), 0.0);
  float sky = 0.5 + 0.5 * n.z;
  vec3 light = v_color * (direct * vec3(1.55, 1.47, 1.36) + sky * vec3(0.30, 0.35, 0.42) + 0.05);
  float fog = 1.0 - exp(-length(v_position - eye) * haze);
  light = mix(light, vec3(0.55, 0.62, 0.70), fog * 0.5);
  light = light / (1.0 + light);
  color = vec4(pow(light, vec3(1.0 / 2.2)), 1.0);
}`;

class Orbit {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext("webgl2", { antialias: true, preserveDrawingBuffer: true });
    this.mesh = null;
    this.onChange = null;
    if (!this.gl) return;
    const gl = this.gl;
    const compile = (type, source) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(shader));
      return shader;
    };
    this.program = gl.createProgram();
    gl.attachShader(this.program, compile(gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(this.program, compile(gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
    gl.linkProgram(this.program);
    this.uniforms = Object.fromEntries(["view_projection", "sun", "eye", "haze", "color", "smooth_normals"].map((n) => [n, gl.getUniformLocation(this.program, n)]));
    this.parts = [];
    this.buffers = [];
    // Big Sky's default sun: 24 degrees up, azimuth 135 degrees from +X toward +Y.
    const elevation = (24 * Math.PI) / 180, azimuth = (135 * Math.PI) / 180;
    this.sun = [Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation)];
    new ResizeObserver(() => this.resize()).observe(canvas);
    canvas.addEventListener("pointerdown", (e) => this.down(e));
    canvas.addEventListener("pointermove", (e) => this.move(e));
    canvas.addEventListener("pointerup", () => { this.drag = null; });
    canvas.addEventListener("pointercancel", () => { this.drag = null; });
    canvas.addEventListener("wheel", (e) => this.wheel(e), { passive: false });
    canvas.addEventListener("dblclick", () => this.home());
    canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  }

  get supported() { return Boolean(this.gl); }

  resize() {
    const box = this.canvas.getBoundingClientRect();
    if (!box.width || !box.height) return;
    const ratio = window.devicePixelRatio || 1;
    this.canvas.width = Math.round(box.width * ratio);
    this.canvas.height = Math.round(box.height * ratio);
    this.draw();
  }

  load(mesh, kind) {
    const gl = this.gl;
    for (const { vao } of this.parts) gl.deleteVertexArray(vao);
    for (const buffer of this.buffers) gl.deleteBuffer(buffer);
    // Primitives of one mesh share their vertices and placements.
    const uploaded = new Map();
    const bind = (target, data) => {
      if (uploaded.has(data)) return gl.bindBuffer(target, uploaded.get(data));
      uploaded.set(data, gl.createBuffer());
      gl.bindBuffer(target, uploaded.get(data));
      gl.bufferData(target, data, gl.STATIC_DRAW);
    };
    const attribute = (location, size, stride, offset, divisor) => {
      gl.enableVertexAttribArray(location);
      gl.vertexAttribPointer(location, size, gl.FLOAT, false, stride, offset);
      gl.vertexAttribDivisor(location, divisor);
    };
    const [position, normal, placement] = ["position", "normal", "placement"].map((name) => gl.getAttribLocation(this.program, name));
    this.parts = mesh.parts.map(({ positions, normals, triangles, matrices, color, smooth }) => {
      const vao = gl.createVertexArray();
      gl.bindVertexArray(vao);
      bind(gl.ARRAY_BUFFER, positions);
      attribute(position, 3, 0, 0, 0);
      bind(gl.ARRAY_BUFFER, normals);
      attribute(normal, 3, 0, 0, 0);
      bind(gl.ARRAY_BUFFER, matrices);
      for (let column = 0; column < 4; column++) attribute(placement + column, 4, 64, column * 16, 1);
      bind(gl.ELEMENT_ARRAY_BUFFER, triangles);
      return { vao, color, smooth, triangles: triangles.length / 3, placements: matrices.length / 16 };
    });
    this.buffers = [...uploaded.values()];
    this.triangles = this.parts.reduce((sum, part) => sum + part.triangles * part.placements, 0);
    this.mesh = { origin: mesh.origin, extent: mesh.extent };
    this.kind = kind;
    this.home();
  }

  // The view sierra_sculpt renders when given no camera.
  home() {
    if (!this.mesh) return;
    const direction = normalize(this.kind === "asset" ? [0.42, -1, 0.23] : [0.22, -1, 0.67]);
    this.vfov = 38;
    this.target = [0, 0, 0];
    this.yaw = Math.atan2(direction[1], direction[0]);
    this.pitch = Math.asin(direction[2]);
    this.distance = (0.6 * Math.hypot(...this.mesh.extent)) / Math.sin((this.vfov * Math.PI) / 360);
    this.changed();
  }

  get eye() {
    const c = Math.cos(this.pitch);
    return add(this.target, scaled([c * Math.cos(this.yaw), c * Math.sin(this.yaw), Math.sin(this.pitch)], this.distance));
  }

  pose() {
    const o = this.mesh.origin;
    return { position: add(this.eye, o), look_at: add(this.target, o), vfov_deg: this.vfov };
  }

  // A pointer can report several moves a frame; only the last is worth drawing.
  changed() {
    cancelAnimationFrame(this.pending);
    this.pending = requestAnimationFrame(() => this.draw());
    this.onChange?.();
  }

  draw(milliseconds = 16) {
    const gl = this.gl;
    if (!gl) return;
    cancelAnimationFrame(this.pending);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.035, 0.039, 0.043, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!this.mesh) return;
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.CULL_FACE);
    gl.useProgram(this.program);
    const span = Math.hypot(...this.mesh.extent);
    const near = Math.max(0.01, this.distance * 0.002), far = this.distance + span * 4;
    const projection = mat4.perspective((this.vfov * Math.PI) / 180, this.canvas.width / this.canvas.height, near, far);
    const eye = this.eye;
    const view = mat4.lookAt(eye, this.target, [0, 0, 1]);
    gl.uniformMatrix4fv(this.uniforms.view_projection, false, Float32Array.from(mat4.multiply(projection, view)));
    gl.uniform3fv(this.uniforms.sun, this.sun);
    gl.uniform3fv(this.uniforms.eye, eye);
    gl.uniform1f(this.uniforms.haze, 1.2 / Math.max(span, 1));
    this.drawn = 0;
    this.refine(milliseconds);
  }

  // Draws eight million triangles, then slices of doubling size until the time is up, and goes on in the next
  // frame: a whole tree can hold ninety million, too many for a modest GPU to turn. A slice takes the same share of
  // every repeated part, so the tree keeps its shape; parts that stand alone, such as a trunk, come first and whole.
  refine(milliseconds) {
    const gl = this.gl, start = performance.now();
    for (let slice = 8e6 / this.triangles; this.drawn < 1; slice *= 2) {
      const from = this.drawn, to = Math.min(1, from + slice);
      for (const part of this.parts) {
        const [first, last] = [from, to].map((share) => 3 * Math.ceil(part.triangles * (part.placements > 1 ? share : Math.ceil(share))));
        if (first === last) continue;
        gl.bindVertexArray(part.vao);
        gl.uniform3fv(this.uniforms.color, part.color);
        gl.uniform1i(this.uniforms.smooth_normals, part.smooth);
        gl.drawElementsInstanced(gl.TRIANGLES, last - first, gl.UNSIGNED_INT, first * 4, part.placements);
      }
      this.drawn = to;
      if (to === 1) return;
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array(4)); // Returns once the GPU is done.
      if (performance.now() - start > milliseconds) {
        this.pending = requestAnimationFrame(() => this.refine(milliseconds));
        return;
      }
    }
  }

  down(event) {
    if (!this.mesh) return;
    this.canvas.setPointerCapture(event.pointerId);
    this.drag = { x: event.clientX, y: event.clientY, pan: event.button !== 0 || event.shiftKey };
  }

  move(event) {
    if (!this.drag) return;
    const dx = event.clientX - this.drag.x, dy = event.clientY - this.drag.y;
    this.drag.x = event.clientX;
    this.drag.y = event.clientY;
    if (this.drag.pan) {
      const forward = normalize(sub(this.target, this.eye));
      const right = normalize(cross(forward, [0, 0, 1])), up = cross(right, forward);
      const metres = (2 * Math.tan((this.vfov * Math.PI) / 360) * this.distance) / this.canvas.clientHeight;
      this.target = add(this.target, add(scaled(right, -dx * metres), scaled(up, dy * metres)));
    } else {
      this.yaw -= dx * 0.006;
      this.pitch = Math.min(1.55, Math.max(-1.55, this.pitch + dy * 0.006));
    }
    this.changed();
  }

  wheel(event) {
    if (!this.mesh) return;
    event.preventDefault();
    this.distance *= Math.exp(event.deltaY * 0.0012);
    this.changed();
  }
}

// Application ------------------------------------------------------------------

const state = {
  items: [],
  item: null,
  mode: null,
  index: 0,
  channel: "beauty",
  pair: [0, 1],
  playing: null,
  metric: null,
  quality: "draft",
  trace: null,
  loaded: null,
  token: 0,
};

const view = new ImageView($("#image"));
const orbit = new Orbit($("#gl"));

function entries(item = state.item) {
  if (!item) return [];
  if (item.kind === "gallery") return item.shots;
  if (item.kind === "sequence") return item.frames.filter((f) => Object.keys(f.channels).length);
  return [];
}

function channelFor(entry) {
  if (!entry) return null;
  if (entry.channels[state.channel]) return state.channel;
  return CHANNELS.map(([key]) => key).find((key) => entry.channels[key]);
}

function modesFor(item) {
  if (!item) return [];
  const count = entries(item).length;
  const modes = [];
  if (item.kind === "gallery") modes.push("image");
  if (item.kind === "sequence" && count) modes.push("sequence");
  if (count > 1) modes.push("compare");
  if (item.spatial) modes.push("orbit");
  return modes;
}

function setStatus(text = "", error = false) {
  const status = $("#status");
  status.textContent = text;
  status.classList.toggle("error", error);
}

function busy(on) { $("#progress").classList.toggle("active", on); }

async function loadWorkspace() {
  try {
    const { items } = await api("/api/workspace");
    state.items = items;
    renderExplorer();
    const wanted = decodeURIComponent(location.hash.slice(1));
    const next = items.find((i) => i.id === (state.item?.id || wanted)) || null;
    if (next) select(next, { keep: Boolean(state.item) });
  } catch (error) {
    setStatus(error.message, true);
  }
}

function renderExplorer() {
  const filter = $("#filter").value.trim().toLowerCase();
  const nav = $("#items");
  nav.replaceChildren();
  for (const [kind, heading] of KINDS) {
    const items = state.items.filter((i) => i.kind === kind &&
      (!filter || `${i.title} ${i.group}`.toLowerCase().includes(filter)));
    if (!items.length) continue;
    nav.append(el("h2", { textContent: heading }));
    for (const item of items) {
      const button = el("button", { type: "button" }, el("span", { textContent: item.title }), el("small", { textContent: item.group }));
      button.setAttribute("aria-current", String(item.id === state.item?.id));
      button.addEventListener("click", () => {
        document.body.classList.remove("explorer-open");
        select(item);
      });
      nav.append(button);
    }
  }
}

function select(item, { keep = false } = {}) {
  const same = state.item?.id === item.id;
  state.item = item;
  if (!keep || !same) {
    state.index = 0;
    state.trace = null;
    const pairs = item.pairs?.length ? item.pairs[0] : null;
    const names = entries(item).map((e) => e.name);
    state.pair = pairs ? pairs.map((n) => names.indexOf(n)) : [0, Math.max(0, names.length - 1)];
    stopPlaying();
  }
  const modes = modesFor(item);
  if (!modes.includes(state.mode) || !same) state.mode = modes[0] || null;
  history.replaceState(null, "", `#${encodeURIComponent(item.id)}`);
  renderExplorer();
  render();
}

function setMode(mode) {
  state.mode = mode;
  stopPlaying();
  render();
}

async function render() {
  const item = state.item;
  const token = ++state.token;
  $("#title").textContent = item ? item.title : "";
  $("#subtitle").textContent = item ? item.group : "";
  $("#empty").hidden = Boolean(item);
  $("#text").textContent = "";
  const modes = $("#modes");
  modes.replaceChildren(...modesFor(item).map((mode) => {
    const button = el("button", { type: "button", textContent: MODE_LABEL[mode] });
    button.setAttribute("aria-pressed", String(mode === state.mode));
    button.addEventListener("click", () => setMode(mode));
    return button;
  }));
  if (modes.children.length < 2) modes.replaceChildren();
  for (const id of ["#timeline", "#compare", "#tracer"]) $(id).hidden = true;
  $("#strip").replaceChildren();
  $("#channels").replaceChildren();
  $("#label-a").textContent = $("#label-b").textContent = "";
  $("#readout").textContent = "";
  $("#gl").hidden = state.mode !== "orbit";
  $("#image").hidden = state.mode === "orbit" && !state.trace;
  renderDetails();
  if (!item) return view.clear();
  try {
    if (state.mode === "image") await renderImage(token);
    else if (state.mode === "sequence") await renderSequence(token);
    else if (state.mode === "compare") await renderCompare(token);
    else if (state.mode === "orbit") await renderOrbit(token);
    else renderText(item);
  } catch (error) {
    if (token === state.token) setStatus(error.message, true);
  }
}

function channelButtons(available, current) {
  const ordered = CHANNELS.map(([key]) => key).filter((key) => available.includes(key));
  if (ordered.length < 2) return;
  $("#channels").replaceChildren(...ordered.map((key, i) => {
    const button = el("button", { type: "button", textContent: CHANNEL_LABEL[key], title: `Key ${i + 1}` });
    button.setAttribute("aria-pressed", String(key === current));
    button.addEventListener("click", () => {
      state.channel = key;
      render();
    });
    return button;
  }));
}

function hoverReadout(sides) {
  view.onHover = async (point) => {
    const readout = $("#readout");
    if (!point) return void (readout.textContent = "");
    const side = sides[point.side] || sides.a;
    const image = side.image;
    const sx = Math.floor((point.x * image.naturalWidth) / view.a.naturalWidth);
    const sy = Math.floor((point.y * image.naturalHeight) / view.a.naturalHeight);
    const pixels = pixelsOf(image);
    const o = (sy * image.naturalWidth + sx) * 4;
    let text = `x ${sx}  y ${sy}  rgb ${pixels[o]} ${pixels[o + 1]} ${pixels[o + 2]}`;
    if (side.values) {
      const values = await loadFloats(side.values);
      const per = Math.round(values.length / (image.naturalWidth * image.naturalHeight));
      const v = values.subarray((sy * image.naturalWidth + sx) * per, (sy * image.naturalWidth + sx + 1) * per);
      if (THERMAL.has(side.channel) && per === 1) text += `  ${v[0].toFixed(1)} K`;
      else if (FLOW.has(side.channel) && per >= 2) text += `  flow ${v[0].toFixed(2)}, ${v[1].toFixed(2)} px`;
      else text += `  ${Array.from(v.slice(0, 3), (x) => x.toPrecision(4)).join(" ")}`;
    }
    readout.textContent = text;
  };
}

function strip(list, current, onPick) {
  $("#strip").replaceChildren(...list.map((entry, i) => {
    const key = channelFor(entry);
    const button = el("button", { type: "button" },
      el("img", { src: entry.channels.beauty || entry.channels[key], alt: "", loading: "lazy", decoding: "async" }),
      el("span", { textContent: entry.name }));
    button.setAttribute("aria-pressed", String(i === current));
    button.addEventListener("click", () => onPick(i));
    return button;
  }));
  $("#strip").children[current]?.scrollIntoView({ block: "nearest", inline: "nearest" });
}

async function renderImage(token) {
  const list = entries();
  state.index = Math.min(state.index, list.length - 1);
  const entry = list[state.index];
  const key = channelFor(entry);
  strip(list, state.index, (i) => { state.index = i; render(); });
  channelButtons(Object.keys(entry.channels), key);
  const image = await loadImage(entry.channels[key]);
  if (token !== state.token) return;
  setStatus(`${image.naturalWidth} × ${image.naturalHeight}`);
  hoverReadout({ a: { image, values: entry.values[key], channel: key } });
  view.show(image);
}

async function renderSequence(token) {
  const list = entries();
  state.index = Math.min(state.index, list.length - 1);
  const frame = list[state.index];
  const key = channelFor(frame);
  $("#timeline").hidden = false;
  const scrub = $("#scrub");
  scrub.max = String(list.length - 1);
  scrub.value = String(state.index);
  $("#clock").textContent = `${frame.name}  t ${Number(frame.time_s ?? 0).toFixed(2)} s  ${state.index + 1}/${list.length}`;
  $("#play").textContent = state.playing ? "❚❚" : "▶";
  channelButtons(Object.keys(frame.channels), key);
  for (const f of list) if (f.channels[key]) loadImage(f.channels[key]).catch(() => {});
  const image = await loadImage(frame.channels[key]);
  if (token !== state.token) return;
  hoverReadout({ a: { image, values: frame.values[key], channel: key } });
  view.show(image);
  renderDetails();
}

async function renderCompare(token) {
  const list = entries();
  $("#compare").hidden = false;
  for (const [n, id] of [[0, "#pick-a"], [1, "#pick-b"]]) {
    const select = $(id);
    select.replaceChildren(...list.map((entry, i) => el("option", { value: String(i), textContent: entry.name })));
    state.pair[n] = Math.min(Math.max(0, state.pair[n]), list.length - 1);
    select.value = String(state.pair[n]);
  }
  const [a, b] = state.pair.map((i) => list[i]);
  const keys = [...new Set([...Object.keys(a.channels), ...Object.keys(b.channels)])];
  const ka = channelFor(a), kb = channelFor(b);
  channelButtons(keys, state.channel in a.channels ? state.channel : ka);
  const [ia, ib] = await Promise.all([loadImage(a.channels[ka]), loadImage(b.channels[kb])]);
  if (token !== state.token) return;
  $("#label-a").textContent = `${a.name} · ${CHANNEL_LABEL[ka]}`;
  $("#label-b").textContent = `${b.name} · ${CHANNEL_LABEL[kb]}`;
  hoverReadout({ a: { image: ia, values: a.values[ka], channel: ka }, b: { image: ib, values: b.values[kb], channel: kb } });
  view.show(ia, ib);
}

async function renderOrbit(token) {
  const item = state.item;
  $("#tracer").hidden = false;
  $("#trace").hidden = Boolean(state.trace);
  $("#orbit").hidden = !state.trace;
  if (!orbit.supported) {
    $("#trace").disabled = true;
    return setStatus("This browser has no WebGL2, so the 3D view is unavailable.", true);
  }
  if (state.trace) return renderTrace(token);
  if (state.loaded !== item.id) {
    orbit.mesh = null;
    orbit.draw();
    $("#trace").disabled = true;
    busy(true);
    setStatus("Exporting geometry…");
    try {
      const job = await runJob("/api/preview", { item: item.id });
      if (token !== state.token) return;
      setStatus("Loading geometry…");
      const buffer = await (await fetch(job.outputs.glb)).arrayBuffer();
      if (token !== state.token) return;
      orbit.load(parseGLB(buffer), job.data.kind);
      state.loaded = item.id;
      setStatus(job.data.kind === "tile" ? "Terrain only; the path trace includes every placement." : "");
    } finally {
      busy(false);
    }
  }
  $("#trace").disabled = false;
  orbit.resize();
  showPose();
}

function showPose() {
  if (!orbit.mesh) return;
  const { position, look_at: target } = orbit.pose();
  const fmt = (v) => v.map((x) => x.toFixed(2)).join(",");
  const pose = $("#pose");
  pose.textContent = `${fmt(position)} → ${fmt(target)}`;
  pose.dataset.flags = `--cam-pos ${fmt(position)} --cam-look ${fmt(target)} --vfov ${orbit.vfov}`;
}

orbit.onChange = () => {
  showPose();
};

async function traceView() {
  const item = state.item;
  const quality = QUALITY[state.quality];
  const aspect = orbit.canvas.clientWidth / orbit.canvas.clientHeight;
  const width = aspect >= 1 ? quality.side : Math.round(quality.side * aspect);
  const height = aspect >= 1 ? Math.round(quality.side / aspect) : quality.side;
  const body = { item: item.id, camera: orbit.pose(), width, height, spp: quality.spp };
  if (item.kind === "sequence") body.frame = entries()[state.index]?.name;
  if ($("#sky").value) body.atmo_preset = $("#sky").value;
  orbit.draw(Infinity);
  const raster = orbit.canvas.toDataURL("image/png");
  const token = state.token;
  $("#trace").disabled = true;
  busy(true);
  setStatus(item.kind === "sequence" ? "Re-simulating to this frame and path tracing…" : "Path tracing…");
  const started = performance.now();
  try {
    const job = await runJob("/api/trace", body);
    if (token !== state.token) return;
    state.trace = { raster, outputs: job.outputs, seconds: job.seconds };
    const sky = body.atmo_preset ? `, ${$("#sky").selectedOptions[0].textContent} sky` : "";
    setStatus(`Path traced ${width} × ${height} at ${quality.spp} spp${sky} in ${((performance.now() - started) / 1000).toFixed(1)} s`);
    render();
  } catch (error) {
    setStatus(error.message, true);
  } finally {
    busy(false);
    $("#trace").disabled = false;
  }
}

async function renderTrace(token) {
  const { raster, outputs } = state.trace;
  const keys = Object.keys(outputs);
  const key = outputs[state.channel] ? state.channel : "beauty";
  channelButtons(keys, key);
  const [a, b] = await Promise.all([loadImage(raster), loadImage(outputs[key])]);
  if (token !== state.token) return;
  $("#label-a").textContent = "Raster preview";
  $("#label-b").textContent = `Path traced · ${CHANNEL_LABEL[key]}`;
  hoverReadout({ a: { image: a }, b: { image: b, channel: key } });
  view.fitted = true;
  view.show(a, b);
}

function renderText(item) {
  const lines = [item.title, ""];
  if (item.summary) lines.push(JSON.stringify(item.summary, null, 2));
  $("#text").textContent = lines.join("\n");
  view.clear();
}

function sparkline(values, current) {
  const width = 300, height = 64, finite = values.filter(Number.isFinite);
  if (finite.length < 2) return null;
  const lo = Math.min(...finite), hi = Math.max(...finite), span = hi - lo || 1;
  const x = (i) => (i / (values.length - 1)) * width, y = (v) => height - 4 - ((v - lo) / span) * (height - 8);
  const points = values.map((v, i) => `${x(i).toFixed(1)},${y(Number.isFinite(v) ? v : lo).toFixed(1)}`).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.innerHTML = `<polyline points="${points}" fill="none" stroke="#8fb3ff" stroke-width="1.5" vector-effect="non-scaling-stroke"/>
    <line x1="${x(current)}" x2="${x(current)}" y1="0" y2="${height}" stroke="#5c626b" stroke-width="1" vector-effect="non-scaling-stroke"/>`;
  return svg;
}

function section(title, ...children) {
  return el("section", {}, el("h3", { textContent: title }), ...children);
}

function table(rows, onPick, selected) {
  const body = el("tbody");
  for (const [key, value] of rows) {
    const row = el("tr", {}, el("td", { textContent: key.replaceAll("_", " ") }), el("td", { textContent: value }));
    if (onPick) {
      row.className = `plottable${key === selected ? " selected" : ""}`;
      row.addEventListener("click", () => onPick(key));
    }
    body.append(row);
  }
  return el("table", {}, body);
}

const fmtNumber = (v) => (Number.isInteger(v) ? String(v) : Math.abs(v) >= 1e4 || (Math.abs(v) < 1e-3 && v) ? v.toExponential(3) : v.toFixed(4));

function renderDetails() {
  const panel = $("#details");
  if (panel.hidden) return;
  const item = state.item;
  panel.replaceChildren();
  if (!item) return;
  if (item.kind === "sequence") {
    const frames = item.frames;
    const list = entries();
    const frame = list[state.index] || frames[0];
    const telemetry = frames.find((f) => f.name === frame?.name)?.telemetry || {};
    const metric = state.metric && state.metric in telemetry ? state.metric : null;
    const parts = [];
    if (metric) parts.push(sparkline(frames.map((f) => f.telemetry[metric]), frames.findIndex((f) => f.name === frame.name)));
    parts.push(table(Object.entries(telemetry).map(([k, v]) => [k, fmtNumber(v)]), (key) => {
      state.metric = key === state.metric ? null : key;
      renderDetails();
    }, metric));
    panel.append(section(`Telemetry · ${frame?.name ?? ""}`, ...parts.filter(Boolean)));
    const folders = [["Physical fields", frame?.fields], ["Sim2Data dataset", frame?.dataset]].filter(([, path]) => path);
    if (folders.length) panel.append(section("Exports", table(folders)));
    if (item.video) panel.append(section("Video", el("a", { href: item.video, target: "_blank", textContent: "Open MP4" })));
    panel.append(section("Scenario", el("pre", { textContent: JSON.stringify(item.scenario, null, 2) })));
    if (item.source_name) panel.append(section("Source", el("pre", { textContent: item.source_name })));
  } else if (item.kind === "gallery") {
    const entry = entries()[state.index];
    if (entry) {
      panel.append(section(entry.name, table(Object.entries(entry.channels).map(([k, url]) => [CHANNEL_LABEL[k], url.split("/").pop()]))));
      const links = Object.entries(entry.channels).map(([k, url]) => el("div", {}, el("a", { href: url, target: "_blank", textContent: `${CHANNEL_LABEL[k]} PNG` })));
      panel.append(section("Files", ...links));
    }
  } else if (item.kind === "bridge") {
    panel.append(section("Sculpt layers", el("pre", { textContent: item.layers.join("\n") || "None" })));
    panel.append(section("Manifest", el("pre", { textContent: JSON.stringify(item.manifest, null, 2) })));
  } else {
    if (item.path) panel.append(section("Path", el("pre", { textContent: item.path })));
    if (item.summary) panel.append(section("Edits", el("pre", { textContent: JSON.stringify(item.summary, null, 2) })));
    if (item.url) panel.append(section("File", el("a", { href: item.url, target: "_blank", textContent: "Open JSON" })));
  }
}

function step(delta) {
  const list = entries();
  if (!list.length || !["image", "sequence"].includes(state.mode)) return;
  state.index = (state.index + delta + list.length) % list.length;
  render();
}

function stopPlaying() {
  if (state.playing) clearInterval(state.playing);
  state.playing = null;
}

function togglePlay() {
  if (state.mode !== "sequence") return;
  if (state.playing) stopPlaying();
  else state.playing = setInterval(() => step(1), 1000 / 6);
  $("#play").textContent = state.playing ? "❚❚" : "▶";
}

// Wiring -------------------------------------------------------------------------

$("#filter").addEventListener("input", renderExplorer);
$("#menu").addEventListener("click", () => document.body.classList.toggle("explorer-open"));
$("#info").addEventListener("click", () => {
  const panel = $("#details");
  panel.hidden = !panel.hidden;
  $("#info").setAttribute("aria-pressed", String(!panel.hidden));
  renderDetails();
});
$("#play").addEventListener("click", togglePlay);
$("#scrub").addEventListener("input", (e) => {
  state.index = Number(e.target.value);
  render();
});
$("#pick-a").addEventListener("change", (e) => { state.pair[0] = Number(e.target.value); render(); });
$("#pick-b").addEventListener("change", (e) => { state.pair[1] = Number(e.target.value); render(); });
$("#trace").addEventListener("click", traceView);
$("#orbit").addEventListener("click", () => { state.trace = null; render(); });
$("#pose").addEventListener("click", () => navigator.clipboard?.writeText($("#pose").dataset.flags || ""));
for (const button of document.querySelectorAll(".segmented button")) {
  button.addEventListener("click", () => {
    state.quality = button.dataset.quality;
    for (const b of document.querySelectorAll(".segmented button")) b.setAttribute("aria-pressed", String(b === button));
  });
}
window.addEventListener("hashchange", () => {
  const item = state.items.find((i) => i.id === decodeURIComponent(location.hash.slice(1)));
  if (item && item.id !== state.item?.id) select(item);
});
document.addEventListener("keydown", (event) => {
  if (event.target.closest("input, select, textarea") || event.metaKey || event.ctrlKey || event.altKey) return;
  if (event.key === "ArrowRight") step(1);
  else if (event.key === "ArrowLeft") step(-1);
  else if (event.key === " ") { event.preventDefault(); togglePlay(); }
  else if (event.key === "i") $("#info").click();
  else if (event.key === "f") { view.fit(); view.draw(); }
  else if (event.key === "Escape" && state.trace) { state.trace = null; render(); }
  else if (/^[1-9]$/.test(event.key)) $("#channels").children[Number(event.key) - 1]?.click();
  else if (event.key === "c" && modesFor(state.item).includes("compare")) setMode("compare");
});

loadWorkspace();
