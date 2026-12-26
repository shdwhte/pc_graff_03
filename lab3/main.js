"use strict";

// Shaders: the whole transformation is one 4x4 matrix (model-view-projection)
const VERTEX_SHADER_SOURCE = `
  attribute vec4 a_Position;
  attribute vec4 a_Color;
  uniform mat4 u_MvpMatrix;
  varying vec4 v_Color;
  void main() {
    gl_Position = u_MvpMatrix * a_Position;
    v_Color = a_Color;
  }
`;

const FRAGMENT_SHADER_SOURCE = `
  precision mediump float;
  varying vec4 v_Color;
  void main() {
    gl_FragColor = v_Color;
  }
`;

// Matrix helpers (column-major order, as WebGL expects)
function identity() {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let col = 0; col < 4; col++) {
    for (let row = 0; row < 4; row++) {
      let sum = 0;
      for (let k = 0; k < 4; k++) {
        sum += a[k * 4 + row] * b[col * 4 + k];
      }
      out[col * 4 + row] = sum;
    }
  }
  return out;
}

function translation(tx, ty, tz) {
  const m = identity();
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  return m;
}

function scaling(sx, sy, sz) {
  const m = identity();
  m[0] = sx;
  m[5] = sy;
  m[10] = sz;
  return m;
}

function rotationX(deg) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
}

function rotationY(deg) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

function rotationZ(deg) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return new Float32Array([c, s, 0, 0, -s, c, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

// Orthographic projection: parallel lines stay parallel, no depth cue
function orthographic(left, right, bottom, top, near, far) {
  const m = identity();
  m[0] = 2 / (right - left);
  m[5] = 2 / (top - bottom);
  m[10] = -2 / (far - near);
  m[12] = -(right + left) / (right - left);
  m[13] = -(top + bottom) / (top - bottom);
  m[14] = -(far + near) / (far - near);
  return m;
}

// Perspective projection: distant objects look smaller
function perspective(fovDeg, aspect, near, far) {
  const f = 1 / Math.tan((fovDeg * Math.PI) / 360);
  const m = new Float32Array(16);
  m[0] = f / aspect;
  m[5] = f;
  m[10] = (far + near) / (near - far);
  m[11] = -1;
  m[14] = (2 * far * near) / (near - far);
  return m;
}

// WebGL initialisation
const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl", { preserveDrawingBuffer: true });
if (!gl) {
  throw new Error("WebGL is not supported by this browser");
}

function compileShader(type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

const program = gl.createProgram();
const vs = compileShader(gl.VERTEX_SHADER, VERTEX_SHADER_SOURCE);
const fs = compileShader(gl.FRAGMENT_SHADER, FRAGMENT_SHADER_SOURCE);
gl.attachShader(program, vs);
gl.attachShader(program, fs);
gl.linkProgram(program);
if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
  throw new Error(gl.getProgramInfoLog(program));
}
gl.useProgram(program);


// Cube geometry: 6 faces x 4 vertices, every face has its own colour (task 3)
const FACE_COLORS = [
  [0.90, 0.15, 0.15], // front  - red
  [0.15, 0.65, 0.20], // back   - green
  [0.15, 0.35, 0.90], // right  - blue
  [0.95, 0.80, 0.10], // left   - yellow
  [0.60, 0.20, 0.75], // top    - purple
  [0.10, 0.75, 0.80], // bottom - cyan
];

const FACES = [
  [[-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]],
  [[1, -1, -1], [-1, -1, -1], [-1, 1, -1], [1, 1, -1]],
  [[1, -1, 1], [1, -1, -1], [1, 1, -1], [1, 1, 1]],
  [[-1, -1, -1], [-1, -1, 1], [-1, 1, 1], [-1, 1, -1]],
  [[-1, 1, 1], [1, 1, 1], [1, 1, -1], [-1, 1, -1]],
  [[-1, -1, -1], [1, -1, -1], [1, -1, 1], [-1, -1, 1]],
];

const positions = [];
const colors = [];
const indices = [];
FACES.forEach((face, f) => {
  face.forEach((v) => {
    positions.push(v[0], v[1], v[2]);
    colors.push(FACE_COLORS[f][0], FACE_COLORS[f][1], FACE_COLORS[f][2]);
  });
  const base = f * 4;
  indices.push(base, base + 1, base + 2, base, base + 2, base + 3);
});

function createAttributeBuffer(data, name, size) {
  const buffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  const location = gl.getAttribLocation(program, name);
  gl.vertexAttribPointer(location, size, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(location);
}

createAttributeBuffer(positions, "a_Position", 3);
createAttributeBuffer(colors, "a_Color", 3);

const indexBuffer = gl.createBuffer();
gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, indexBuffer);
gl.bufferData(
  gl.ELEMENT_ARRAY_BUFFER,
  new Uint8Array(indices),
  gl.STATIC_DRAW
);

const u_MvpMatrix = gl.getUniformLocation(program, "u_MvpMatrix");

gl.enable(gl.DEPTH_TEST);
gl.clearColor(0.97, 0.97, 0.97, 1.0);

// Scene state
const CAMERA_DISTANCE = 6.0;
const START_ANGLES = [25, -35, 0];

let projection = "ortho"; // "ortho" | "persp" | "both"
let running = true;
let angles = START_ANGLES.slice();
let time = 0;

const ui = {
  speedX: document.getElementById("speedX"),
  speedY: document.getElementById("speedY"),
  speedZ: document.getElementById("speedZ"),
  offsetZ: document.getElementById("offsetZ"),
  rotate: document.getElementById("chkRotate"),
  scale: document.getElementById("chkScale"),
  move: document.getElementById("chkMove"),
};

// Rendering
function modelMatrix() {
  // Model = Translate * RotateZ * RotateY * RotateX * Scale
  let s = 0.9;
  let tx = 0;
  let tz = Number(ui.offsetZ.value);
  if (ui.scale.checked) {
    s *= 1 + 0.25 * Math.sin(2.0 * time);
  }
  if (ui.move.checked) {
    tx = 0.6 * Math.sin(1.2 * time);
    tz += 1.5 * Math.sin(0.8 * time);
  }
  let m = scaling(s, s, s);
  m = multiply(rotationX(angles[0]), m);
  m = multiply(rotationY(angles[1]), m);
  m = multiply(rotationZ(angles[2]), m);
  m = multiply(translation(tx, 0, tz), m);
  return m;
}

function projectionMatrix(kind, aspect) {
  if (kind === "ortho") {
    const h = 2.5;
    return orthographic(-h * aspect, h * aspect, -h, h, 0.1, 100);
  }
  return perspective(45, aspect, 0.1, 100);
}

function drawCube(x, y, width, height, kind) {
  gl.viewport(x, y, width, height);
  const proj = projectionMatrix(kind, width / height);
  const view = translation(0, 0, -CAMERA_DISTANCE);
  const mvp = multiply(proj, multiply(view, modelMatrix()));
  gl.uniformMatrix4fv(u_MvpMatrix, false, mvp);
  gl.drawElements(gl.TRIANGLES, indices.length, gl.UNSIGNED_BYTE, 0);
}

function render() {
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const w = canvas.width;
  const h = canvas.height;
  if (projection === "both") {
    drawCube(0, 0, w / 2, h, "ortho");
    drawCube(w / 2, 0, w / 2, h, "persp");
  } else {
    drawCube(0, 0, w, h, projection);
  }
  updateStatus();
}

const PROJECTION_NAMES = {
  ortho: "ортогональна",
  persp: "перспективна",
  both: "ліворуч ортогональна, праворуч перспективна",
};

function updateStatus() {
  document.getElementById("status").textContent =
    `Проекція: ${PROJECTION_NAMES[projection]} | ` +
    `Кути X/Y/Z: ${angles.map((a) => a.toFixed(0)).join("/")}° | ` +
    (running ? "анімація працює" : "анімація на паузі");
}


// Animation loop (task 4)
let lastTimestamp = null;

function tick(timestamp) {
  if (lastTimestamp === null) {
    lastTimestamp = timestamp;
  }
  const dt = (timestamp - lastTimestamp) / 1000;
  lastTimestamp = timestamp;

  if (running) {
    time += dt;
    if (ui.rotate.checked) {
      angles[0] = (angles[0] + Number(ui.speedX.value) * dt) % 360;
      angles[1] = (angles[1] + Number(ui.speedY.value) * dt) % 360;
      angles[2] = (angles[2] + Number(ui.speedZ.value) * dt) % 360;
    }
  }
  render();
  requestAnimationFrame(tick);
}

// Controls
const projButtons = {
  ortho: document.getElementById("btnOrtho"),
  persp: document.getElementById("btnPersp"),
  both: document.getElementById("btnBoth"),
};

function setProjection(kind) {
  projection = kind;
  Object.keys(projButtons).forEach((key) => {
    projButtons[key].classList.toggle("active", key === kind);
  });
}

projButtons.ortho.addEventListener("click", () => setProjection("ortho"));
projButtons.persp.addEventListener("click", () => setProjection("persp"));
projButtons.both.addEventListener("click", () => setProjection("both"));

const pauseButton = document.getElementById("btnPause");
pauseButton.addEventListener("click", () => {
  running = !running;
  pauseButton.textContent = running ? "Пауза" : "Продовжити";
});

document.getElementById("btnReset").addEventListener("click", () => {
  angles = START_ANGLES.slice();
  time = 0;
});

[
  ["speedX", "outSpeedX", 0],
  ["speedY", "outSpeedY", 0],
  ["speedZ", "outSpeedZ", 0],
  ["offsetZ", "outOffsetZ", 1],
].forEach(([inputId, outputId, digits]) => {
  const input = document.getElementById(inputId);
  const output = document.getElementById(outputId);
  input.addEventListener("input", () => {
    output.textContent = Number(input.value).toFixed(digits);
  });
});

requestAnimationFrame(tick);