import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";

import { fatSegments, loop } from "./lines";
import { GLSL_OUTPUT_COLOR, GLSL_UV_VERTEX } from "./shaders";
import type { SceneState } from "./timeline";
import type { TurnData } from "./types";

// The board: the game window as a plane through the village (XY, normal +Z), for what
// lies on the screen and not on the ground: the resource bar with its OCR fields. One
// board unit is 1/16 of the window width.

export const BOARD_W = 16;

// HUD strip crop of scripts/build_walkthrough_data.py, in frame pixels.
const HUD_STRIP = { x0: 0, y0: 0, x1: 1400, y1: 92 };
/** The part of the crop that is the resource bar, in frame pixels: the map shows past it. */
const BAR = { x1: 1281, y1: 88 };
/** The bar's wooden frame at its right end, px. */
const BAR_FRAME = 24;

export type Board = {
  group: THREE.Group;
  /** Window size in board units. */
  W: number;
  H: number;
  update: (S: SceneState) => void;
  /** Normalised image point (top-left origin) to board coordinates. */
  toBoard: (nx: number, ny: number) => THREE.Vector2;
  /** Centre of the top edge of each OCR field, in the HUD layer's coordinates. */
  fieldCenters: Record<string, THREE.Vector3>;
  /** The resource bar's OCR fields; its origin is the middle of the bar. */
  hud: THREE.Group;
  hudSize: THREE.Vector2;
};

type HudLayer = {
  group: THREE.Group;
  fields: LineSegments2[];
  fieldCenters: Record<string, THREE.Vector3>;
  size: THREE.Vector2;
};

/** How far field `i` is read, 0..1: the fields go one after the other, left to right. */
export const fieldRead = (values: number, i: number): number => THREE.MathUtils.clamp(values * 1.8 - i * 0.14, 0, 1);

type ToBoard = (nx: number, ny: number) => THREE.Vector2;

type Bar = { mesh: THREE.Mesh; uniforms: { uMap: { value: THREE.Texture }; uPart: { value: THREE.Vector2 }; uOn: { value: number } } };

/** The game's resource bar, from the recording, in its place at the top of the window. */
const createBar = (data: TurnData, hudTexture: THREE.Texture, toBoard: ToBoard): Bar => {
  const a = toBoard(0, 0);
  const b = toBoard(BAR.x1 / data.frame.width, BAR.y1 / data.frame.height);
  const uniforms = {
    uMap: { value: hudTexture },
    uPart: { value: new THREE.Vector2(BAR.x1 / HUD_STRIP.x1, BAR.y1 / HUD_STRIP.y1) },
    uOn: { value: 0 },
  };
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(b.x - a.x, a.y - b.y),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      // It lies in the middle of the village, and nothing there may cut through it.
      depthTest: false,
      depthWrite: false,
      vertexShader: GLSL_UV_VERTEX,
      fragmentShader: /* glsl */ `
        uniform sampler2D uMap;
        uniform vec2 uPart;
        uniform float uOn;
        varying vec2 vUv;
        void main() {
          vec2 uv = vec2(vUv.x * uPart.x, 1.0 - (1.0 - vUv.y) * uPart.y);
          gl_FragColor = vec4(texture2D(uMap, uv).rgb, uOn);
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  mesh.position.set((a.x + b.x) / 2, (a.y + b.y) / 2, 0);
  // Over the boxes on the village.
  mesh.renderOrder = 4;

  return { mesh, uniforms };
};

/** The OCR fields on the resource bar, outlined in the overlay's gold, each lit as it is read. */
const createHudLayer = (data: TurnData, toBoard: ToBoard, size: THREE.Vector2): HudLayer => {
  const hudW = ((HUD_STRIP.x1 - HUD_STRIP.x0) / data.frame.width) * size.x;
  const hudH = ((HUD_STRIP.y1 - HUD_STRIP.y0) / data.frame.height) * size.y;
  const hudBase = toBoard(
    (HUD_STRIP.x0 + HUD_STRIP.x1) / 2 / data.frame.width,
    (HUD_STRIP.y0 + HUD_STRIP.y1) / 2 / data.frame.height,
  );
  const group = new THREE.Group();
  const fieldCenters: Record<string, THREE.Vector3> = {};
  const fields: LineSegments2[] = [];

  for (const [name, rect] of Object.entries(data.hud.fields)) {
    const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = rect;
    const a = toBoard(x0, y0).sub(hudBase);
    // The last field's crop reaches past the bar.
    const b = toBoard(Math.min(x1, (BAR.x1 - BAR_FRAME) / data.frame.width), y1).sub(hudBase);
    const corners = [a, new THREE.Vector2(b.x, a.y), b, new THREE.Vector2(a.x, b.y)].map((v) => new THREE.Vector3(v.x, v.y, 0.01));

    const field = fatSegments(loop(corners), { color: new THREE.Color(1, 0.8, 0.16), width: 1.5, opacity: 0 });

    field.material.depthTest = false;
    field.renderOrder = 5;
    fields.push(field);
    fieldCenters[name] = new THREE.Vector3((a.x + b.x) / 2, Math.max(a.y, b.y), 0.05);
  }

  group.add(...fields);
  group.position.set(hudBase.x, hudBase.y, 0.02);

  return { group, fields, fieldCenters, size: new THREE.Vector2(hudW, hudH) };
};

export const createBoard = (data: TurnData, hudTexture: THREE.Texture): Board => {
  const W = BOARD_W;
  const H = (W * data.frame.height) / data.frame.width;
  const group = new THREE.Group();

  const toBoard: ToBoard = (nx, ny) => new THREE.Vector2((nx - 0.5) * W, (0.5 - ny) * H);

  const bar = createBar(data, hudTexture, toBoard);
  const hud = createHudLayer(data, toBoard, new THREE.Vector2(W, H));

  group.add(bar.mesh, hud.group);

  const update = (S: SceneState): void => {
    bar.uniforms.uOn.value = S.hud.focus;
    bar.mesh.visible = S.hud.focus > 0.001;

    hud.group.visible = S.hud.fields > 0.001;
    hud.fields.forEach((field, i) => {
      field.material.opacity = S.hud.fields * Math.min(1, fieldRead(S.hud.values, i) * 3);
    });
  };

  return { group, W, H, update, toBoard, fieldCenters: hud.fieldCenters, hud: hud.group, hudSize: hud.size };
};
