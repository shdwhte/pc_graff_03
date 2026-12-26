"use strict";

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------
const POINT_SIZE = 8.0;
const CIRCLE_SEGMENTS = 64;
const FLOATS_PER_VERTEX = 6; // x, y, r, g, b, a

const MODE_POINT = "point";
const MODE_TRIANGLE = "triangle";
const MODE_CIRCLE = "circle";

const MODE_NAMES = {
  point: "точки",
  triangle: "трикутник",
  circle: "коло",
};

// ---------------------------------------------------------------------------
// Shaders (vertex colour is passed as an attribute, see task 2)
// ---------------------------------------------------------------------------
const VERTEX_SHADER_SOURCE = `
  attribute vec2 vPosition;
  attribute vec4 vColor;
  varying vec4 fColor;
  void main() {
    gl_Position = vec4(vPosition, 0.0, 1.0);
    gl_PointSize = ${POINT_SIZE.toFixed(1)};
    fColor = vColor;
  }
`;

const FRAGMENT_SHADER_SOURCE = `
  precision mediump float;
  varying vec4 fColor;
  void main() {
    gl_FragColor = fColor;
  }
`;

// ---------------------------------------------------------------------------
// WebGL initialisation
// ---------------------------------------------------------------------------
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

const program = createProgram(VERTEX_SHADER_SOURCE, FRAGMENT_SHADER_SOURCE);
gl.useProgram(program);

const vertexBuffer = gl.createBuffer();
gl.bindBuffer(gl.ARRAY_BUFFER, vertexBuffer);

const BYTES = Float32Array.BYTES_PER_ELEMENT;
const STRIDE = FLOATS_PER_VERTEX * BYTES;

const vPosition = gl.getAttribLocation(program, "vPosition");
gl.vertexAttribPointer(vPosition, 2, gl.FLOAT, false, STRIDE, 0);
gl.enableVertexAttribArray(vPosition);

const vColor = gl.getAttribLocation(program, "vColor");
gl.vertexAttribPointer(vColor, 4, gl.FLOAT, false, STRIDE, 2 * BYTES);
gl.enableVertexAttribArray(vColor);

// ---------------------------------------------------------------------------
// Application state
// ---------------------------------------------------------------------------
let mode = MODE_POINT;
let currentColor = [0, 0, 0];
let backgroundColor = [1, 1, 1];
let drawCalls = 0;

// All vertices ever created: {x, y, color} in clip space.
let vertices = [];
// Index arrays (indices into `vertices`).
let pointIndices = [];
let triangleIndices = [];
let circleIndices = []; // each item: [centre, rim0, rim1, ..., rimN]

// Vertices waiting for the rest of the figure.
let pendingTriangle = [];
let pendingCircleCentre = null;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
function parseColor(value) {
  return value.split(",").map(Number);
}

// Task 1: convert mouse position to clip space using the bounding rectangle
// of the canvas, so the point appears exactly under the cursor.
function getCanvasPosition(event) {
  const rect = event.target.getBoundingClientRect();
  const px = (event.clientX - rect.left) * (canvas.width / rect.width);
  const py = (event.clientY - rect.top) * (canvas.height / rect.height);
  return { px: px, py: py };
}

function pixelsToClip(px, py) {
  return [
    (2 * px) / canvas.width - 1,
    (2 * (canvas.height - py)) / canvas.height - 1,
  ];
}

function addVertex(x, y, color) {
  vertices.push({ x: x, y: y, color: color.slice() });
  return vertices.length - 1;
}

function removeFromArray(array, value) {
  const position = array.indexOf(value);
  if (position !== -1) {
    array.splice(position, 1);
  }
}

function pushVertexData(target, index) {
  const v = vertices[index];
  target.push(v.x, v.y, v.color[0], v.color[1], v.color[2], 1.0);
}


// Rendering: triangles, circles and finally points (on top).
// The number of gl.drawArrays calls is kept minimal:
// one call for all triangles, one for all points, one per circle fan.

function render() {
  const bg = backgroundColor;
  gl.clearColor(bg[0], bg[1], bg[2], 1);
  gl.clear(gl.COLOR_BUFFER_BIT);
  drawCalls = 0;

  const data = [];
  let offset = 0;
  const calls = [];

  if (triangleIndices.length > 0) {
    triangleIndices.forEach((i) => pushVertexData(data, i));
    calls.push([gl.TRIANGLES, offset, triangleIndices.length]);
    offset += triangleIndices.length;
  }

  circleIndices.forEach((circle) => {
    circle.forEach((i) => pushVertexData(data, i));
    calls.push([gl.TRIANGLE_FAN, offset, circle.length]);
    offset += circle.length;
  });

  if (pointIndices.length > 0) {
    pointIndices.forEach((i) => pushVertexData(data, i));
    calls.push([gl.POINTS, offset, pointIndices.length]);
    offset += pointIndices.length;
  }

  if (calls.length > 0) {
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(data), gl.DYNAMIC_DRAW);
    calls.forEach((c) => gl.drawArrays(c[0], c[1], c[2]));
    drawCalls = calls.length;
  }

  updateStatus();
}

function updateStatus() {
  let hint = "";
  if (mode === MODE_TRIANGLE) {
    hint = ` | Вершин трикутника поставлено: ${pendingTriangle.length}/3`;
  } else if (mode === MODE_CIRCLE) {
    hint =
      pendingCircleCentre === null
        ? " | Клікніть, щоб задати центр кола"
        : " | Клікніть, щоб задати радіус кола";
  }
  document.getElementById("status").textContent =
    `Режим: ${MODE_NAMES[mode]} | Точок: ${pointIndices.length}` +
    ` | Трикутників: ${triangleIndices.length / 3}` +
    ` | Кіл: ${circleIndices.length}` +
    ` | Викликів gl.drawArrays: ${drawCalls}` +
    hint;
}

// Mouse handling
function handlePoint(x, y) {
  pointIndices.push(addVertex(x, y, currentColor));
}

// Task 3: the first two vertices of a triangle are shown as points,
// the third click turns them into one triangle.
function handleTriangle(x, y) {
  const index = addVertex(x, y, currentColor);
  pointIndices.push(index);
  pendingTriangle.push(index);

  if (pendingTriangle.length === 3) {
    pendingTriangle.forEach((i) => {
      removeFromArray(pointIndices, i);
      triangleIndices.push(i);
    });
    pendingTriangle = [];
  }
}

// Task 4: the first click sets the centre, the second click sets the radius.
function handleCircle(x, y, px, py) {
  if (pendingCircleCentre === null) {
    const index = addVertex(x, y, currentColor);
    pointIndices.push(index);
    pendingCircleCentre = index;
    return;
  }

  const centre = vertices[pendingCircleCentre];
  const centrePx = (centre.x + 1) * canvas.width / 2;
  const centrePy = canvas.height - (centre.y + 1) * canvas.height / 2;
  const radius = Math.hypot(px - centrePx, py - centrePy);

  const circle = [pendingCircleCentre];
  for (let k = 0; k <= CIRCLE_SEGMENTS; k++) {
    const angle = (2 * Math.PI * k) / CIRCLE_SEGMENTS;
    const rx = centre.x + (radius * Math.cos(angle)) / (canvas.width / 2);
    const ry = centre.y + (radius * Math.sin(angle)) / (canvas.height / 2);
    circle.push(addVertex(rx, ry, centre.color));
  }

  removeFromArray(pointIndices, pendingCircleCentre);
  circleIndices.push(circle);
  pendingCircleCentre = null;
}

canvas.addEventListener("mousedown", (event) => {
  const pos = getCanvasPosition(event);
  const clip = pixelsToClip(pos.px, pos.py);

  if (mode === MODE_POINT) {
    handlePoint(clip[0], clip[1]);
  } else if (mode === MODE_TRIANGLE) {
    handleTriangle(clip[0], clip[1]);
  } else {
    handleCircle(clip[0], clip[1], pos.px, pos.py);
  }
  render();
});

// Controls
const modeButtons = {
  point: document.getElementById("btnPoint"),
  triangle: document.getElementById("btnTriangle"),
  circle: document.getElementById("btnCircle"),
};

function setMode(newMode) {
  mode = newMode;
  // unfinished figures stay on the canvas as ordinary points
  pendingTriangle = [];
  pendingCircleCentre = null;
  Object.keys(modeButtons).forEach((key) => {
    modeButtons[key].classList.toggle("active", key === newMode);
  });
  render();
}

modeButtons.point.addEventListener("click", () => setMode(MODE_POINT));
modeButtons.triangle.addEventListener("click", () => setMode(MODE_TRIANGLE));
modeButtons.circle.addEventListener("click", () => setMode(MODE_CIRCLE));

// Task 2: colour of new figures
document.getElementById("colorMenu").addEventListener("change", (event) => {
  currentColor = parseColor(event.target.value);
});

// Task 2: background colour that is used after the canvas is cleared
document.getElementById("bgMenu").addEventListener("change", (event) => {
  backgroundColor = parseColor(event.target.value);
});

// Task 2: clear button
document.getElementById("btnClear").addEventListener("click", () => {
  vertices = [];
  pointIndices = [];
  triangleIndices = [];
  circleIndices = [];
  pendingTriangle = [];
  pendingCircleCentre = null;
  render();
});

render();