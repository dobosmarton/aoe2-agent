import * as THREE from "three";

import { categoryColor } from "../categories";
import { easeInOutCubic } from "./easing";
import { FEED_WIDTH } from "./feed";
import { el, type Label, type Labels } from "./labels";
import { fatSegments, lineMaterial } from "./lines";
import { GLSL_OUTPUT_COLOR, GLSL_UV_VERTEX } from "./shaders";
import type { SceneState } from "./timeline";
import type { TurnEntity } from "./types";

// Detect: the detector as a building that rises out of the village. The village is its
// ground floor, the network's input, inside the outline of the captured window. The other
// stages are glass floors over it, each rising from the floor below: three feature maps at
// strides 8, 16 and 32 (coarser grids, drawn from the live capture's own edges and
// brightness, feed.ts), and the head, whose cells light up where a detection is centred, in
// its category colour. Every point of a floor lies over the ground it shows. A pulse runs up
// through them; then the head's cells drop onto the village as boxes (boxes.ts).

// The model's input is 1280 x 736 (letterboxed); stride s gives a (736/s) x (1280/s) map.
const LAYERS = [
  { name: "input", note: "letterbox 736 × 1280", grid: [1, 1], mode: 0 },
  { name: "stride 8", note: "92 × 160", grid: [160, 92], mode: 1 },
  { name: "stride 16", note: "46 × 80", grid: [80, 46], mode: 2 },
  { name: "stride 32", note: "23 × 40", grid: [40, 23], mode: 3 },
  { name: "head", note: "65 classes · NMS 0.5", grid: [40, 23], mode: 4 },
] as const;

type Layer = (typeof LAYERS)[number];

/** Each floor's size as a fraction of the window's (deeper stages are smaller), and its height over the ground in tiles. */
const FLOOR_SCALE = [1, 0.74, 0.6, 0.48, 0.38];
const FLOOR_HEIGHT = [0, 17, 27.5, 36.5, 44];

/** The head's floor, where the boxes come from. */
export const HEAD_FLOOR = { scale: FLOOR_SCALE[LAYERS.length - 1], height: FLOOR_HEIGHT[LAYERS.length - 1] };

/** `pulse` runs from 0 to this, one unit per floor. */
const PULSE_END = LAYERS.length;

const FLOOR_FRAGMENT = /* glsl */ `
  uniform sampler2D uMap, uHead;
  uniform float uMode, uFill, uRim, uActive;
  uniform vec2 uGrid;
  varying vec2 vUv;
  float lum(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }
  vec3 colormap(float t) {
    // Navy to blue to cyan to white, like an activation heatmap.
    vec3 a = vec3(0.02, 0.05, 0.14);
    vec3 b = vec3(0.1, 0.32, 0.95);
    vec3 c = vec3(0.35, 0.9, 1.2);
    vec3 d = vec3(1.4, 1.5, 1.6);
    return t < 0.4 ? mix(a, b, t / 0.4) : (t < 0.75 ? mix(b, c, (t - 0.4) / 0.35) : mix(c, d, (t - 0.75) / 0.25));
  }
  void main() {
    vec3 c = vec3(0.1, 0.32, 0.95);
    // How solid a cell is: quiet ones are clear glass, so the floors below show through.
    float solid = 0.0;
    if (uMode > 3.5) {
      vec4 h = texture2D(uHead, vUv);
      c = mix(vec3(0.03, 0.06, 0.15), h.rgb * 1.6, h.a);
      solid = mix(0.45, 1.0, h.a);
    } else if (uMode > 0.5) {
      vec2 uvc = (floor(vUv * uGrid) + 0.5) / uGrid;
      float bias = log2(${FEED_WIDTH}.0 / uGrid.x);
      vec2 d = 1.0 / uGrid;
      float l = lum(texture2D(uMap, uvc, bias).rgb);
      float lx = lum(texture2D(uMap, uvc + vec2(d.x, 0.0), bias).rgb);
      float ly = lum(texture2D(uMap, uvc + vec2(0.0, d.y), bias).rgb);
      float edge = clamp(length(vec2(lx - l, ly - l)) * 4.0, 0.0, 1.0);
      // Early maps respond to edges; deeper ones to larger structures.
      float t = uMode < 1.5 ? edge : (uMode < 2.5 ? mix(edge, l, 0.35) : smoothstep(0.1, 0.9, mix(edge, 1.0 - l, 0.5)));
      t = clamp(t * 1.1, 0.0, 1.0);
      c = colormap(t);
      solid = mix(0.4, 0.95, smoothstep(0.05, 0.6, t));
    } else {
      // The village itself: light passes over it as it is read.
      solid = 0.15 * uActive;
    }
    // Cell lines, one pixel wide; they fade out where cells get too small to draw.
    vec2 g = vUv * uGrid;
    vec2 fw = max(fwidth(g), vec2(1e-5));
    vec2 toLine = abs(fract(g - 0.5) - 0.5) / fw;
    float gridLine = (1.0 - smoothstep(0.0, 1.0, min(toLine.x, toLine.y))) * (1.0 - smoothstep(0.12, 0.3, max(fw.x, fw.y)));
    c = mix(c, vec3(0.5, 0.75, 1.4), gridLine * 0.25);
    // Glass: a crisp lit rim.
    vec2 px = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
    float rim = 1.0 - smoothstep(0.6, 1.8, min(px.x, px.y));
    c = c * (0.5 + 0.5 * uActive) + vec3(0.55, 0.85, 1.8) * rim * (0.6 + 0.8 * uActive);
    gl_FragColor = vec4(c, mix(uFill * solid, uRim, rim));
    ${GLSL_OUTPUT_COLOR}
  }
`;

type FloorUniforms = {
  uMap: { value: THREE.Texture };
  uHead: { value: THREE.Texture };
  uMode: { value: number };
  uGrid: { value: THREE.Vector2 };
  uFill: { value: number };
  uRim: { value: number };
  uActive: { value: number };
};

type Floor = {
  mesh: THREE.Mesh;
  uniforms: FloorUniforms;
  label: Label;
};

/** The captured window laid on the ground, in tiles. */
export type WindowSize = { width: number; depth: number };

export type Stack = {
  group: THREE.Group;
  update: (state: SceneState["stack"]) => void;
  /** Lights the head's cells for these detections. */
  setHead: (entities: readonly TurnEntity[]) => void;
};

/** The head's cells (its 40 x 23 grid), lit in the category colour where a detection's centre falls. */
const createHead = (): { texture: THREE.DataTexture; light: (entities: readonly TurnEntity[]) => void } => {
  const [columns, rows] = LAYERS[LAYERS.length - 1].grid;
  const cells = new Uint8Array(columns * rows * 4);
  const texture = new THREE.DataTexture(cells, columns, rows, THREE.RGBAFormat);
  const color = new THREE.Color();

  texture.colorSpace = THREE.SRGBColorSpace;
  texture.magFilter = texture.minFilter = THREE.NearestFilter;
  texture.needsUpdate = true;

  const light = (entities: readonly TurnEntity[]): void => {
    cells.fill(0);

    for (const e of entities) {
      const cx = THREE.MathUtils.clamp(Math.floor((e.x + e.w / 2) * columns), 0, columns - 1);
      const cy = THREE.MathUtils.clamp(Math.floor((1 - (e.y + e.h / 2)) * rows), 0, rows - 1);

      color.set(categoryColor(e.cat));
      cells.set([color.r * 255, color.g * 255, color.b * 255, 255], (cy * columns + cx) * 4);
    }

    texture.needsUpdate = true;
  };

  return { texture, light };
};

/** Each floor starts this much later than the one below, and takes this long (in `unfold` units). */
const UNFOLD_STAGGER = 0.16;
const UNFOLD_TIME = 0.52;

// Over the terrain and under the sprites, so the trees stand in front of the outline;
// the glass over everything that stands on the ground, and under the boxes.
const GROUND_ORDER = 0.4;
const GLASS_ORDER = 2;

const createFloorMesh = (layer: Layer, i: number, picture: THREE.Texture, headTexture: THREE.Texture, size: WindowSize, labels: Labels): Floor => {
  const uniforms: FloorUniforms = {
    uMap: { value: picture },
    uHead: { value: headTexture },
    uMode: { value: layer.mode },
    uGrid: { value: new THREE.Vector2(layer.grid[0], layer.grid[1]) },
    uFill: { value: 0 },
    uRim: { value: 0 },
    uActive: { value: 0 },
  };
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(size.width, size.depth).rotateX(-Math.PI / 2),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      vertexShader: GLSL_UV_VERTEX,
      fragmentShader: FLOOR_FRAGMENT,
    }),
  );

  mesh.renderOrder = i === 0 ? GROUND_ORDER : GLASS_ORDER;

  // At the corner that is leftmost from the detector's shot; the ground floor reaches
  // far enough to the left to have its label below.
  const label = labels.add(el("wt3d-layer", `<span>${layer.name}</span><i>${layer.note}</i>`), {
    at: (out) => out.set(-size.width / 2, 0, size.depth / 2).applyMatrix4(mesh.matrixWorld),
    offset: i === 0 ? [0, 20] : [-10, 0],
    align: i === 0 ? [0.7, 0] : [1, 0.5],
  });

  return { mesh, uniforms, label };
};

/** Each floor's corners to the next floor's. */
const connectorSegments = ({ width, depth }: WindowSize): number[] => {
  const corner = (floor: number, sx: number, sz: number): number[] => [
    (sx * width * FLOOR_SCALE[floor]) / 2,
    FLOOR_HEIGHT[floor],
    (sz * depth * FLOOR_SCALE[floor]) / 2,
  ];

  return LAYERS.slice(1).flatMap((_, below) =>
    ([[-1, -1], [1, -1], [1, 1], [-1, 1]] as const).flatMap(([sx, sz]) => [...corner(below, sx, sz), ...corner(below + 1, sx, sz)]),
  );
};

/** `size`: the captured window on the ground, `picture`: the live capture. */
export const createStack = (picture: THREE.Texture, labels: Labels, size: WindowSize): Stack => {
  const group = new THREE.Group();
  const head = createHead();
  const floors = LAYERS.map((layer, i) => createFloorMesh(layer, i, picture, head.texture, size, labels));

  // Local +x runs to the right on the game's screen, +z down it.
  group.rotation.y = Math.PI / 4;
  group.add(...floors.map(({ mesh }) => mesh));

  const connectorMaterial = lineMaterial({ color: new THREE.Color(0.45, 0.75, 1.6), width: 1, opacity: 0 });

  connectorMaterial.depthTest = false;

  const connectors = fatSegments(connectorSegments(size), connectorMaterial);

  connectors.renderOrder = GLASS_ORDER;
  group.add(connectors);

  const update = ({ window, unfold, pulse, alpha, glass }: SceneState["stack"]): void => {
    group.visible = alpha > 0.002 && window > 0.002;

    if (!group.visible) {
      for (const { label } of floors) {
        label.opacity = 0;
      }

      return;
    }

    let below = { scale: FLOOR_SCALE[0], height: FLOOR_HEIGHT[0] };

    floors.forEach(({ mesh, uniforms, label }, i) => {
      const t = i === 0 ? 1 : easeInOutCubic((unfold - (i - 1) * UNFOLD_STAGGER) / UNFOLD_TIME);
      const scale = THREE.MathUtils.lerp(below.scale, FLOOR_SCALE[i], t);
      const height = THREE.MathUtils.lerp(below.height, FLOOR_HEIGHT[i], t);
      const passing = 1 - THREE.MathUtils.smoothstep(Math.abs(pulse - (i + 0.5)), 0, 1.1);
      const passed = pulse > i + 0.5;
      const shown = i === 0 ? alpha * window : alpha * glass * THREE.MathUtils.smoothstep(t, 0, 0.35);

      mesh.position.y = height;
      mesh.scale.set(scale, 1, scale);
      below = { scale, height };

      uniforms.uFill.value = shown;
      uniforms.uRim.value = shown;
      uniforms.uActive.value = i === 0 ? passing * THREE.MathUtils.smoothstep(pulse, 0, 0.4) : Math.max(passing, passed ? 0.45 : 0);
      label.opacity =
        alpha * glass * THREE.MathUtils.smoothstep(i === 0 ? unfold : t, 0.7, 1) * (0.55 + 0.45 * Math.max(passing, passed ? 1 : 0));
    });

    connectorMaterial.opacity =
      alpha * glass * THREE.MathUtils.smoothstep(unfold, 0.85, 1) * (0.25 + 0.35 * THREE.MathUtils.clamp(pulse / PULSE_END, 0, 1));
  };

  return { group, update, setHead: head.light };
};
