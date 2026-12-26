"use strict";

// Shader sources. The crate and the lid use two separate shader programs.
// M = Trans * RotX * RotY * Scale, V = Basis * Eye, P = Pers
const VS_CRATE = `
  attribute vec3 a_coords;
  attribute vec3 a_colors;
  uniform mat4 u_RotY;
  uniform mat4 u_RotX;
  uniform mat4 u_Scale;
  uniform mat4 u_Trans;
  uniform mat4 u_Basis;
  uniform mat4 u_Eye;
  uniform mat4 u_Pers;
  varying vec3 v_color;
  void main() {
    mat4 M = u_Trans * u_RotX * u_RotY * u_Scale;
    mat4 V = u_Basis * u_Eye;
    mat4 P = u_Pers;
    mat4 MVP = P * V * M;
    gl_Position = MVP * vec4(a_coords, 1.0);
    v_color = a_colors;
  }
`;

// The lid has one extra matrix (u_Lid): it moves the scaled cube onto the
// top of the crate and rotates it around the hinge (back upper edge).
const VS_LID = `
  attribute vec3 a_coords;
  attribute vec3 a_colors;
  uniform mat4 u_RotY;
  uniform mat4 u_RotX;
  uniform mat4 u_Scale;
  uniform mat4 u_Trans;
  uniform mat4 u_Lid;
  uniform mat4 u_Basis;
  uniform mat4 u_Eye;
  uniform mat4 u_Pers;
  varying vec3 v_color;
  void main() {
    mat4 M = u_Trans * u_RotX * u_RotY * u_Lid * u_Scale;
    mat4 V = u_Basis * u_Eye;
    mat4 P = u_Pers;
    mat4 MVP = P * V * M;
    gl_Position = MVP * vec4(a_coords, 1.0);
    v_color = a_colors;
  }
`;

const FS = `
  precision mediump float;
  varying vec3 v_color;
  void main() {
    gl_FragColor = vec4(v_color, 1.0);
  }
`;

// Constants and state
const STEP_DEG = 15;
const MAX_OPEN_DEG = 110;
const FOV = 45.0;
const NEAR = 1.0;
const FAR = 10.0;
const EYE = [0.0, 0.5, 4.5];
const LID_SCALE = [1.1, 0.12, 1.1];
const LID_HINGE = [0.0, 0.5, -0.55];

let thetaX = 30; // initial angles: 30 degrees around X and Y
let thetaY = 30;
let openAngle = 0;

const canvas = document.getElementById("glcanvas");
const gl = canvas.getContext("webgl", { preserveDrawingBuffer: true });
if (!gl) {
  throw new Error("WebGL is not supported by this browser");
}

const crate = {};
const lid = {};

// Geometry: both objects use the same cube coordinates (task 1)
const H = 0.5; // half of the cube edge
const CUBE_FACES = [
  [[-H, -H, H], [H, -H, H], [H, H, H], [-H, H, H]],
  [[H, -H, -H], [-H, -H, -H], [-H, H, -H], [H, H, -H]],
  [[H, -H, H], [H, -H, -H], [H, H, -H], [H, H, H]],
  [[-H, -H, -H], [-H, -H, H], [-H, H, H], [-H, H, -H]],
  [[-H, H, H], [H, H, H], [H, H, -H], [-H, H, -H]],
  [[-H, -H, -H], [H, -H, -H], [H, -H, H], [-H, -H, H]],
];

// Task 2: arbitrary colours (front, back, right, left, top, bottom)
const CRATE_COLORS = [
  [1.0, 0.0, 0.0],
  [0.0, 0.7, 0.0],
  [0.0, 0.8, 0.8],
  [0.1, 0.1, 0.1],
  [0.0, 0.0, 1.0],
  [1.0, 0.9, 0.0],
];

const LID_COLORS = [
  [0.55, 0.55, 1.0],
  [0.0, 0.5, 0.5],
  [0.0, 0.6, 0.6],
  [0.2, 0.2, 0.2],
  [0.5, 0.5, 0.0],
  [0.8, 0.3, 0.8],
];

function buildPositions() {
  const data = [];
  CUBE_FACES.forEach((face) => face.forEach((v) => data.push(...v)));
  return data;
}

function buildColors(faceColors) {
  const data = [];
  faceColors.forEach((c) => {
    for (let i = 0; i < 4; i++) {
      data.push(...c);
    }
  });
  return data;
}

function buildIndices() {
  const data = [];
  for (let f = 0; f < 6; f++) {
    const b = f * 4;
    data.push(b, b + 1, b + 2, b, b + 2, b + 3);
  }
  return new Uint8Array(data);
}

// Matrix helpers (column-major order)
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

function translationMatrix(tx, ty, tz) {
  const m = identity();
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
  return m;
}

function rotationXMatrix(deg) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return new Float32Array([1, 0, 0, 0, 0, c, s, 0, 0, -s, c, 0, 0, 0, 0, 1]);
}

function rotationYMatrix(deg) {
  const r = (deg * Math.PI) / 180;
  const c = Math.cos(r);
  const s = Math.sin(r);
  return new Float32Array([c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]);
}

// Functions that write matrices into shader uniforms (requirement 3)
function rotate_Y(thetaY, loc) {
  gl.uniformMatrix4fv(loc, false, rotationYMatrix(thetaY));
}

function rotate_X(thetaX, loc) {
  gl.uniformMatrix4fv(loc, false, rotationXMatrix(thetaX));
}

function scale_M(sx, sy, sz, loc) {
  const m = identity();
  m[0] = sx;
  m[5] = sy;
  m[10] = sz;
  gl.uniformMatrix4fv(loc, false, m);
}

function translate_M(tx, ty, tz, loc) {
  gl.uniformMatrix4fv(loc, false, translationMatrix(tx, ty, tz));
}

// Perspective matrix, see the formula in the theoretical part
function perspective(aspect, fov, near, far, loc) {
  const t = Math.tan(((fov / 2) * Math.PI) / 180);
  const pa = 1.0 / (aspect * t);
  const pb = 1.0 / t;
  const pc = -(far + near) / (far - near);
  const pd = -(2.0 * far * near) / (far - near);
  const persMat = new Float32Array([
    pa, 0.0, 0.0, 0.0,
    0.0, pb, 0.0, 0.0,
    0.0, 0.0, pc, -1.0,
    0.0, 0.0, pd, 0.0,
  ]);
  gl.uniformMatrix4fv(loc, false, persMat);
}

// Camera: basis vectors of the camera frame and the eye position
function camera(xe, ye, ze, locBasis, locEye) {
  gl.uniformMatrix4fv(locBasis, false, identity());
  gl.uniformMatrix4fv(locEye, false, translationMatrix(-xe, -ye, -ze));
}

// Lid matrix: put the scaled cube on top of the crate, then rotate it
// around the hinge. A positive angle lifts the front edge of the lid.
function lidMatrix(angleDeg, loc) {
  const h = LID_HINGE;
  const onTop = translationMatrix(0, 0.5 + LID_SCALE[1] / 2, 0);
  let m = multiply(translationMatrix(-h[0], -h[1], -h[2]), onTop);
  m = multiply(rotationXMatrix(-angleDeg), m);
  m = multiply(translationMatrix(h[0], h[1], h[2]), m);
  gl.uniformMatrix4fv(loc, false, m);
}

// Upload attribute data from the CPU and connect it with the shader
// attribute at location loc
function passAttribData(data, att_buffer, loc) {
  gl.bindBuffer(gl.ARRAY_BUFFER, att_buffer);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.STATIC_DRAW);
  gl.vertexAttribPointer(loc, 3, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(loc);
}

// Initialisation: initGL_1 for the crate, initGL_2 for the lid
function compileShader(type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader));
  }
  return shader;
}

function createProgram(vsSource, fsSource) {
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl.VERTEX_SHADER, vsSource));
  gl.attachShader(program, compileShader(gl.FRAGMENT_SHADER, fsSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  return program;
}

function getLocations(obj, uniformNames) {
  obj.loc = {
    a_coords: gl.getAttribLocation(obj.program, "a_coords"),
    a_colors: gl.getAttribLocation(obj.program, "a_colors"),
  };
  uniformNames.forEach((name) => {
    obj.loc[name] = gl.getUniformLocation(obj.program, name);
  });
}

const COMMON_UNIFORMS = [
  "u_RotY", "u_RotX", "u_Scale", "u_Trans", "u_Basis", "u_Eye", "u_Pers",
];

function initGL_1() {
  crate.program = createProgram(VS_CRATE, FS);
  getLocations(crate, COMMON_UNIFORMS);
  crate.coords = buildPositions();
  crate.colors = buildColors(CRATE_COLORS);
  crate.coordBuffer = gl.createBuffer();
  crate.colorBuffer = gl.createBuffer();
  crate.indexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, crate.indexBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, buildIndices(), gl.STATIC_DRAW);
}

function initGL_2() {
  lid.program = createProgram(VS_LID, FS);
  getLocations(lid, COMMON_UNIFORMS.concat(["u_Lid"]));
  lid.coords = buildPositions(); // the same coordinates as the crate
  lid.colors = buildColors(LID_COLORS);
  lid.coordBuffer = gl.createBuffer();
  lid.colorBuffer = gl.createBuffer();
  lid.indexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, lid.indexBuffer);
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, buildIndices(), gl.STATIC_DRAW);
}

// Drawing: draw_crate and draw_lid (perspective projection, task 3)
function setCommonUniforms(obj, scale) {
  const aspect = canvas.width / canvas.height;
  rotate_Y(thetaY, obj.loc.u_RotY);
  rotate_X(thetaX, obj.loc.u_RotX);
  scale_M(scale[0], scale[1], scale[2], obj.loc.u_Scale);
  translate_M(0, 0, 0, obj.loc.u_Trans);
  camera(EYE[0], EYE[1], EYE[2], obj.loc.u_Basis, obj.loc.u_Eye);
  perspective(aspect, FOV, NEAR, FAR, obj.loc.u_Pers);
}

function drawObject(obj) {
  passAttribData(obj.coords, obj.coordBuffer, obj.loc.a_coords);
  passAttribData(obj.colors, obj.colorBuffer, obj.loc.a_colors);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, obj.indexBuffer);
  gl.drawElements(gl.TRIANGLES, 36, gl.UNSIGNED_BYTE, 0);
}

function draw_crate() {
  gl.useProgram(crate.program);
  setCommonUniforms(crate, [1.0, 1.0, 1.0]);
  drawObject(crate);
}

function draw_lid() {
  gl.useProgram(lid.program);
  setCommonUniforms(lid, LID_SCALE);
  lidMatrix(openAngle, lid.loc.u_Lid);
  drawObject(lid);
}

function render() {
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  draw_crate();
  draw_lid();
  document.getElementById("status").textContent =
    `Поворот навколо Y: ${thetaY}° | Нахил навколо X: ${thetaX}° | ` +
    `Кришка відкрита на ${openAngle}°`;
}

// Keyboard and buttons (tasks 4 and 5)
function rotateBox(direction) {
  thetaY = (thetaY + direction * STEP_DEG) % 360;
  render();
}

function moveLid(direction) {
  openAngle += direction * STEP_DEG;
  openAngle = Math.max(0, Math.min(MAX_OPEN_DEG, openAngle));
  render();
}

window.addEventListener("keydown", (event) => {
  const actions = {
    ArrowLeft: () => rotateBox(-1),
    ArrowRight: () => rotateBox(1),
    ArrowUp: () => moveLid(1),
    ArrowDown: () => moveLid(-1),
  };
  if (actions[event.key]) {
    event.preventDefault();
    actions[event.key]();
  }
});

function bindButton(id, handler) {
  document.getElementById(id).addEventListener("click", handler);
}

bindButton("btnLeft", () => rotateBox(-1));
bindButton("btnRight", () => rotateBox(1));
bindButton("btnUp", () => moveLid(1));
bindButton("btnDown", () => moveLid(-1));

// Start
initGL_1();
initGL_2();
gl.enable(gl.DEPTH_TEST);
gl.clearColor(0.9, 0.9, 0.9, 1.0);
render();