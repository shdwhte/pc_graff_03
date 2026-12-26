"use strict";

// Shaders. Both programs use the Phong reflection model
// (ambient + diffuse + specular), but compute it in different places:
//  - Phong shading: per fragment (normals are interpolated)
//  - Gouraud shading: per vertex (colours are interpolated)
const LIGHTING_FUNCTION = `
  uniform vec3 u_LightPos;    // light position in the eye space
  uniform vec3 u_LightColor;
  uniform vec3 u_Color;
  uniform float u_Ambient;
  uniform float u_Diffuse;
  uniform float u_Specular;
  uniform float u_Shininess;

  vec3 phongLighting(vec3 position, vec3 normal) {
    vec3 N = normalize(normal);
    vec3 toLight = u_LightPos - position;
    float dist = length(toLight);
    vec3 L = toLight / dist;
    vec3 V = normalize(-position);
    vec3 R = reflect(-L, N);

    // linear attenuation 1 / (d + K)
    float attenuation = 1.0 / (1.0 + 0.08 * dist);
    float diff = max(dot(N, L), 0.0);
    float spec = 0.0;
    if (diff > 0.0) {
      spec = pow(max(dot(R, V), 0.0), u_Shininess);
    }
    vec3 ambient = u_Ambient * u_Color;
    vec3 diffuse = u_Diffuse * diff * u_Color * u_LightColor;
    vec3 specular = u_Specular * spec * u_LightColor;
    return ambient + attenuation * 1.6 * (diffuse + specular);
  }
`;

const VS_PHONG = `
  attribute vec3 a_Position;
  attribute vec3 a_Normal;
  uniform mat4 u_ModelView;
  uniform mat4 u_Projection;
  uniform mat3 u_NormalMatrix;
  varying vec3 v_Position;
  varying vec3 v_Normal;
  void main() {
    vec4 pos = u_ModelView * vec4(a_Position, 1.0);
    v_Position = pos.xyz;
    v_Normal = u_NormalMatrix * a_Normal;
    gl_Position = u_Projection * pos;
  }
`;

const FS_PHONG = `
  precision mediump float;
  varying vec3 v_Position;
  varying vec3 v_Normal;
  ${LIGHTING_FUNCTION}
  void main() {
    vec3 color = phongLighting(v_Position, v_Normal);
    gl_FragColor = vec4(min(color, vec3(1.0)), 1.0);
  }
`;

const VS_GOURAUD = `
  attribute vec3 a_Position;
  attribute vec3 a_Normal;
  uniform mat4 u_ModelView;
  uniform mat4 u_Projection;
  uniform mat3 u_NormalMatrix;
  varying vec3 v_Color;
  ${LIGHTING_FUNCTION}
  void main() {
    vec4 pos = u_ModelView * vec4(a_Position, 1.0);
    vec3 normal = u_NormalMatrix * a_Normal;
    v_Color = min(phongLighting(pos.xyz, normal), vec3(1.0));
    gl_Position = u_Projection * pos;
  }
`;

const FS_GOURAUD = `
  precision mediump float;
  varying vec3 v_Color;
  void main() {
    gl_FragColor = vec4(v_Color, 1.0);
  }
`;

// Small unlit program that marks the position of the light source
const VS_MARKER = `
  attribute vec3 a_Position;
  uniform mat4 u_ModelView;
  uniform mat4 u_Projection;
  void main() {
    gl_Position = u_Projection * u_ModelView * vec4(a_Position, 1.0);
    gl_PointSize = 12.0;
  }
`;

const FS_MARKER = `
  precision mediump float;
  uniform vec3 u_LightColor;
  void main() {
    gl_FragColor = vec4(u_LightColor, 1.0);
  }
`;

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

function translation(tx, ty, tz) {
  const m = identity();
  m[12] = tx;
  m[13] = ty;
  m[14] = tz;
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

// The model has only rotations (no scaling), so the normal matrix is the
// upper-left 3x3 part of the model-view matrix
function normalMatrix(modelView) {
  return new Float32Array([
    modelView[0], modelView[1], modelView[2],
    modelView[4], modelView[5], modelView[6],
    modelView[8], modelView[9], modelView[10],
  ]);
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

function createProgramInfo(vsSource, fsSource, attributes, uniforms) {
  const program = gl.createProgram();
  gl.attachShader(program, compileShader(gl.VERTEX_SHADER, vsSource));
  gl.attachShader(program, compileShader(gl.FRAGMENT_SHADER, fsSource));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program));
  }
  const info = { program: program, attrib: {}, uniform: {} };
  attributes.forEach((n) => {
    info.attrib[n] = gl.getAttribLocation(program, n);
  });
  uniforms.forEach((n) => {
    info.uniform[n] = gl.getUniformLocation(program, n);
  });
  return info;
}

const LIGHT_UNIFORMS = [
  "u_ModelView", "u_Projection", "u_NormalMatrix", "u_LightPos",
  "u_LightColor", "u_Color", "u_Ambient", "u_Diffuse", "u_Specular",
  "u_Shininess",
];
const MESH_ATTRIBS = ["a_Position", "a_Normal"];

const programs = {
  phong: createProgramInfo(VS_PHONG, FS_PHONG, MESH_ATTRIBS, LIGHT_UNIFORMS),
  gouraud: createProgramInfo(
    VS_GOURAUD, FS_GOURAUD, MESH_ATTRIBS, LIGHT_UNIFORMS
  ),
  marker: createProgramInfo(
    VS_MARKER, FS_MARKER, ["a_Position"],
    ["u_ModelView", "u_Projection", "u_LightColor"]
  ),
};

// Geometry generators: positions, normals and indices
function createSphere(radius, latBands, lonBands) {
  const pos = [];
  const nor = [];
  const idx = [];
  for (let i = 0; i <= latBands; i++) {
    const theta = (i * Math.PI) / latBands;
    for (let j = 0; j <= lonBands; j++) {
      const phi = (j * 2 * Math.PI) / lonBands;
      const x = Math.cos(phi) * Math.sin(theta);
      const y = Math.cos(theta);
      const z = Math.sin(phi) * Math.sin(theta);
      nor.push(x, y, z);
      pos.push(radius * x, radius * y, radius * z);
    }
  }
  for (let i = 0; i < latBands; i++) {
    for (let j = 0; j < lonBands; j++) {
      const a = i * (lonBands + 1) + j;
      const b = a + lonBands + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { pos: pos, nor: nor, idx: idx };
}

function createTorus(R, r, ringSteps, tubeSteps) {
  const pos = [];
  const nor = [];
  const idx = [];
  for (let i = 0; i <= ringSteps; i++) {
    const u = (i * 2 * Math.PI) / ringSteps;
    for (let j = 0; j <= tubeSteps; j++) {
      const v = (j * 2 * Math.PI) / tubeSteps;
      const nx = Math.cos(v) * Math.cos(u);
      const ny = Math.sin(v);
      const nz = Math.cos(v) * Math.sin(u);
      nor.push(nx, ny, nz);
      pos.push(
        (R + r * Math.cos(v)) * Math.cos(u),
        r * Math.sin(v),
        (R + r * Math.cos(v)) * Math.sin(u)
      );
    }
  }
  for (let i = 0; i < ringSteps; i++) {
    for (let j = 0; j < tubeSteps; j++) {
      const a = i * (tubeSteps + 1) + j;
      const b = a + tubeSteps + 1;
      idx.push(a, b, a + 1, b, b + 1, a + 1);
    }
  }
  return { pos: pos, nor: nor, idx: idx };
}

function createCube(h) {
  const faces = [
    { n: [0, 0, 1], u: [1, 0, 0], v: [0, 1, 0] },
    { n: [0, 0, -1], u: [-1, 0, 0], v: [0, 1, 0] },
    { n: [1, 0, 0], u: [0, 0, -1], v: [0, 1, 0] },
    { n: [-1, 0, 0], u: [0, 0, 1], v: [0, 1, 0] },
    { n: [0, 1, 0], u: [1, 0, 0], v: [0, 0, -1] },
    { n: [0, -1, 0], u: [1, 0, 0], v: [0, 0, 1] },
  ];
  const corners = [[-1, -1], [1, -1], [1, 1], [-1, 1]];
  const pos = [];
  const nor = [];
  const idx = [];
  faces.forEach((f, k) => {
    corners.forEach((c) => {
      for (let a = 0; a < 3; a++) {
        pos.push(h * (f.n[a] + c[0] * f.u[a] + c[1] * f.v[a]));
        nor.push(f.n[a]);
      }
    });
    const b = k * 4;
    idx.push(b, b + 1, b + 2, b, b + 2, b + 3);
  });
  return { pos: pos, nor: nor, idx: idx };
}

function createBuffer(target, array) {
  const buffer = gl.createBuffer();
  gl.bindBuffer(target, buffer);
  gl.bufferData(target, array, gl.STATIC_DRAW);
  return buffer;
}

function createMesh(data) {
  return {
    posBuffer: createBuffer(gl.ARRAY_BUFFER, new Float32Array(data.pos)),
    norBuffer: createBuffer(gl.ARRAY_BUFFER, new Float32Array(data.nor)),
    idxBuffer: createBuffer(
      gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(data.idx)
    ),
    count: data.idx.length,
  };
}

const meshes = {
  sphere: createMesh(createSphere(1.3, 48, 64)),
  cube: createMesh(createCube(0.9)),
  torus: createMesh(createTorus(1.0, 0.45, 64, 32)),
};

const markerBuffer = createBuffer(
  gl.ARRAY_BUFFER, new Float32Array([0, 0, 0])
);

// Scene state and user interface
const CAMERA_DISTANCE = 5.0;
const START_ANGLE_Y = 30;

let angleY = START_ANGLE_Y;
let orbitAngle = 0;
let lastTime = null;

const el = (id) => document.getElementById(id);
const ui = {
  shape: el("shapeMenu"),
  shading: el("shadingMenu"),
  objColor: el("objColor"),
  lightColor: el("lightColor"),
  bgColor: el("bgColor"),
  ambient: el("ambient"),
  diffuse: el("diffuse"),
  specular: el("specular"),
  shininess: el("shininess"),
  lightX: el("lightX"),
  lightY: el("lightY"),
  lightZ: el("lightZ"),
  rotate: el("chkRotate"),
  orbit: el("chkOrbit"),
};

function hexToRgb(hex) {
  return [1, 3, 5].map((i) => parseInt(hex.substr(i, 2), 16) / 255);
}

// World position of the light (it can move along a circle around the Y axis)
function lightWorldPosition() {
  const x = Number(ui.lightX.value);
  const y = Number(ui.lightY.value);
  const z = Number(ui.lightZ.value);
  const r = (orbitAngle * Math.PI) / 180;
  return [
    x * Math.cos(r) + z * Math.sin(r),
    y,
    -x * Math.sin(r) + z * Math.cos(r),
  ];
}

// Rendering
function bindMesh(info, mesh) {
  gl.bindBuffer(gl.ARRAY_BUFFER, mesh.posBuffer);
  gl.vertexAttribPointer(info.attrib.a_Position, 3, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(info.attrib.a_Position);
  gl.bindBuffer(gl.ARRAY_BUFFER, mesh.norBuffer);
  gl.vertexAttribPointer(info.attrib.a_Normal, 3, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(info.attrib.a_Normal);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, mesh.idxBuffer);
}

function drawObject(view, projection, lightEye) {
  const info = programs[ui.shading.value];
  const mesh = meshes[ui.shape.value];
  gl.useProgram(info.program);
  bindMesh(info, mesh);

  const model = multiply(rotationX(20), rotationY(angleY));
  const modelView = multiply(view, model);
  const u = info.uniform;
  gl.uniformMatrix4fv(u.u_ModelView, false, modelView);
  gl.uniformMatrix4fv(u.u_Projection, false, projection);
  gl.uniformMatrix3fv(u.u_NormalMatrix, false, normalMatrix(modelView));
  gl.uniform3fv(u.u_LightPos, lightEye);
  gl.uniform3fv(u.u_LightColor, hexToRgb(ui.lightColor.value));
  gl.uniform3fv(u.u_Color, hexToRgb(ui.objColor.value));
  gl.uniform1f(u.u_Ambient, Number(ui.ambient.value));
  gl.uniform1f(u.u_Diffuse, Number(ui.diffuse.value));
  gl.uniform1f(u.u_Specular, Number(ui.specular.value));
  gl.uniform1f(u.u_Shininess, Number(ui.shininess.value));
  gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_SHORT, 0);
}

function drawLightMarker(view, projection, lightWorld) {
  const info = programs.marker;
  gl.useProgram(info.program);
  gl.bindBuffer(gl.ARRAY_BUFFER, markerBuffer);
  gl.vertexAttribPointer(info.attrib.a_Position, 3, gl.FLOAT, false, 0, 0);
  gl.enableVertexAttribArray(info.attrib.a_Position);
  const modelView = multiply(view, translation(...lightWorld));
  gl.uniformMatrix4fv(info.uniform.u_ModelView, false, modelView);
  gl.uniformMatrix4fv(info.uniform.u_Projection, false, projection);
  gl.uniform3fv(info.uniform.u_LightColor, hexToRgb(ui.lightColor.value));
  gl.drawArrays(gl.POINTS, 0, 1);
}

function render() {
  const bg = hexToRgb(ui.bgColor.value);
  gl.clearColor(bg[0], bg[1], bg[2], 1.0);
  gl.viewport(0, 0, canvas.width, canvas.height);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const projection = perspective(45, canvas.width / canvas.height, 1, 20);
  const view = translation(0, 0, -CAMERA_DISTANCE);
  const lightWorld = lightWorldPosition();
  // light position in the eye space: LightEye = View * LightWorld
  const lightEye = [
    lightWorld[0], lightWorld[1], lightWorld[2] - CAMERA_DISTANCE,
  ];

  drawObject(view, projection, lightEye);
  drawLightMarker(view, projection, lightWorld);

  el("status").textContent =
    `Затінення: ${ui.shading.options[ui.shading.selectedIndex].text} | ` +
    `Положення світла: ${lightWorld.map((v) => v.toFixed(1)).join("; ")}`;
}

function tick(timestamp) {
  if (lastTime === null) {
    lastTime = timestamp;
  }
  const dt = (timestamp - lastTime) / 1000;
  lastTime = timestamp;
  if (ui.rotate.checked) {
    angleY = (angleY + 40 * dt) % 360;
  }
  if (ui.orbit.checked) {
    orbitAngle = (orbitAngle + 60 * dt) % 360;
  }
  render();
  requestAnimationFrame(tick);
}

// Event handlers
[
  ["ambient", "outAmbient", 2],
  ["diffuse", "outDiffuse", 2],
  ["specular", "outSpecular", 2],
  ["shininess", "outShininess", 0],
  ["lightX", "outLightX", 1],
  ["lightY", "outLightY", 1],
  ["lightZ", "outLightZ", 1],
].forEach(([inputId, outputId, digits]) => {
  const input = el(inputId);
  const output = el(outputId);
  input.addEventListener("input", () => {
    output.textContent = Number(input.value).toFixed(digits);
  });
});

el("btnReset").addEventListener("click", () => {
  angleY = START_ANGLE_Y;
  orbitAngle = 0;
});

gl.enable(gl.DEPTH_TEST);
requestAnimationFrame(tick);