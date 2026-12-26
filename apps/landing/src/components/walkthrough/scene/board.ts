import * as THREE from "three";
import type { LineSegments2 } from "three/addons/lines/LineSegments2.js";

import { categoryColor } from "../categories";
import { createFlatBoxes, LAND_DELAY_SPAN, LAND_DURATION } from "./boxes";
import { fatSegments, loop } from "./lines";
import { GLSL_OUTPUT_COLOR, GLSL_UV_VERTEX } from "./shaders";
import type { SceneState } from "./timeline";
import type { TurnData, TurnEntity } from "./types";

// The board: the captured frame as a plane in the XY plane (normal +Z), with the
// detections raised from it as glowing wireframe volumes and the OCR fields outlined on
// its resource bar. One board unit is 1/16 of the frame width.

export const BOARD_W = 16;

// HUD strip crop of scripts/build_walkthrough_data.py, in frame pixels.
const HUD_STRIP = { x0: 0, y0: 0, x1: 1400, y1: 92 };

export type Board = {
  group: THREE.Group;
  /** Frame size in board units. */
  W: number;
  H: number;
  update: (S: SceneState) => void;
  /** Normalised image point (top-left origin) to board coordinates. */
  toBoard: (nx: number, ny: number) => THREE.Vector2;
  /** Top-left corner of an entity's box on the frame, in board coordinates; it rides the box as it lands. */
  entityTop: (e: TurnEntity, out: THREE.Vector3) => THREE.Vector3;
  /** Number of boxes on the frame at the current landing. */
  landedCount: () => number;
  /** Centre of the top edge of each OCR field, in the HUD layer's coordinates. */
  fieldCenters: Record<string, THREE.Vector3>;
  /** The resource bar's OCR fields; its origin is the middle of the bar. */
  hud: THREE.Group;
  hudSize: THREE.Vector2;
};

type FrameUniforms = {
  uMap: { value: THREE.Texture };
  /** The village turns into the frame, from the middle outwards, 0..1. */
  uReveal: { value: number };
  uDim: { value: number };
  uHud: { value: THREE.Texture };
  uHudFocus: { value: number };
  uHudRect: { value: THREE.Vector4 };
  /** The frame's size in board units. */
  uSize: { value: THREE.Vector2 };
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

/** The captured frame: how it comes out of the village, the light on the resource bar and the dimming behind the loops. */
const createFramePlane = (
  data: TurnData,
  frameTexture: THREE.Texture,
  hudTexture: THREE.Texture,
  size: THREE.Vector2,
): { mesh: THREE.Mesh; uniforms: FrameUniforms } => {
  const hudRect = new THREE.Vector4(
    HUD_STRIP.x0 / data.frame.width,
    1 - HUD_STRIP.y1 / data.frame.height,
    HUD_STRIP.x1 / data.frame.width,
    1 - HUD_STRIP.y0 / data.frame.height,
  );
  const uniforms: FrameUniforms = {
    uMap: { value: frameTexture },
    uReveal: { value: 0 },
    uDim: { value: 0 },
    uHud: { value: hudTexture },
    uHudFocus: { value: 0 },
    uHudRect: { value: hudRect },
    uSize: { value: size },
  };
  const mesh = new THREE.Mesh(
    new THREE.PlaneGeometry(size.x, size.y),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      // It starts in the middle of the village, and nothing there may cut through it.
      depthFunc: THREE.AlwaysDepth,
      vertexShader: GLSL_UV_VERTEX,
      fragmentShader: /* glsl */ `
        uniform sampler2D uMap, uHud;
        uniform float uReveal, uDim, uHudFocus;
        uniform vec4 uHudRect;
        uniform vec2 uSize;
        varying vec2 vUv;
        void main() {
          vec3 c = texture2D(uMap, vUv).rgb;
          // The resource bar: its full-resolution crop in place, the light falling off softly around it.
          vec2 inHud = step(uHudRect.xy, vUv) * step(vUv, uHudRect.zw);
          vec3 bar = texture2D(uHud, (vUv - uHudRect.xy) / (uHudRect.zw - uHudRect.xy)).rgb;
          c = mix(c, bar, inHud.x * inHud.y * uHudFocus);
          vec2 beyond = max(vec2(vUv.x - uHudRect.z, uHudRect.y - vUv.y) * uSize, 0.0);
          c *= mix(1.0, mix(1.0, 0.3, smoothstep(0.0, 1.6, length(beyond))), uHudFocus);
          // Dimmed, cooled frame behind the decision loops.
          float lum = dot(c, vec3(0.299, 0.587, 0.114));
          c = mix(c, vec3(lum) * vec3(0.5, 0.62, 0.95), uDim * 0.75) * (1.0 - uDim * 0.55);
          // Soft edge, so the plane does not end on a hard line.
          vec2 e = smoothstep(vec2(0.0), vec2(0.012, 0.02), vUv) * smoothstep(vec2(0.0), vec2(0.012, 0.02), 1.0 - vUv);
          // A wide, soft front: no edge of it ever shows.
          float reach = length((vUv - 0.5) * vec2(1.0, 0.8)) / 0.65;
          float shown = smoothstep(0.0, 1.0, uReveal * 2.0 - reach);
          gl_FragColor = vec4(c * (0.35 + 0.65 * e.x * e.y), shown);
          if (gl_FragColor.a < 0.003) discard;
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  // Over the village's sprites, under everything drawn on the frame.
  mesh.renderOrder = 2;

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
    const b = toBoard(x1, y1).sub(hudBase);
    const corners = [a, new THREE.Vector2(b.x, a.y), b, new THREE.Vector2(a.x, b.y)].map((v) => new THREE.Vector3(v.x, v.y, 0.01));

    fields.push(fatSegments(loop(corners), { color: new THREE.Color(1, 0.8, 0.16), width: 1.5, opacity: 0 }));
    fieldCenters[name] = new THREE.Vector3((a.x + b.x) / 2, Math.max(a.y, b.y), 0.05);
  }

  group.add(...fields);
  group.position.set(hudBase.x, hudBase.y, 0.02);

  return { group, fields, fieldCenters, size: new THREE.Vector2(hudW, hudH) };
};

export const createBoard = (data: TurnData, frameTexture: THREE.Texture, hudTexture: THREE.Texture): Board => {
  const W = BOARD_W;
  const H = (W * data.frame.height) / data.frame.width;
  const size = new THREE.Vector2(W, H);
  const group = new THREE.Group();

  const toBoard: ToBoard = (nx, ny) => new THREE.Vector2((nx - 0.5) * W, (0.5 - ny) * H);

  const frame = createFramePlane(data, frameTexture, hudTexture, size);

  group.add(frame.mesh);

  // Detection boxes land on the frame outwards from the Town Center, each with a small overshoot.
  const townCenter = data.entities.find((e) => e.cls === "town_center") ?? data.entities[0];
  const townCenterPoint = toBoard(townCenter.x + townCenter.w / 2, townCenter.y + townCenter.h / 2);
  const maxDist = Math.hypot(W, H) / 2;

  const delayOf = (e: TurnEntity, i: number): number => {
    const c = toBoard(e.x + e.w / 2, e.y + e.h / 2);

    return Math.min(1, (c.distanceTo(townCenterPoint) / maxDist) * 0.9 + (((i * 7919) % 97) / 97) * 0.1);
  };

  const delays = new Map(data.entities.map((e, i) => [e, delayOf(e, i)]));
  const boxes = createFlatBoxes(
    data.entities.map((e) => ({
      x: e.x,
      y: e.y,
      w: e.w,
      h: e.h,
      color: new THREE.Color(categoryColor(e.cat)),
      delay: delays.get(e) ?? 0,
    })),
    size,
  );

  group.add(boxes.mesh);

  const landed = (e: TurnEntity): number => {
    const progress = (boxes.uniforms.uLand.value - (delays.get(e) ?? 0) * LAND_DELAY_SPAN) / LAND_DURATION;

    return THREE.MathUtils.clamp(progress, 0, 1);
  };

  const landedCount = (): number => data.entities.filter((e) => landed(e) > 0.5).length;

  const entityTop = (e: TurnEntity, out: THREE.Vector3): THREE.Vector3 => {
    const c = toBoard(e.x, e.y);

    return out.set(c.x, c.y, 0.05 + (1 - landed(e)) * 0.5);
  };

  const hud = createHudLayer(data, toBoard, size);

  group.add(hud.group);

  const update = (S: SceneState): void => {
    frame.uniforms.uReveal.value = S.slab.on;
    frame.uniforms.uDim.value = S.frame.dim;
    frame.uniforms.uHudFocus.value = S.hud.focus;

    boxes.uniforms.uLand.value = S.boxes.rise;
    boxes.uniforms.uAlpha.value = S.boxes.alpha;
    boxes.mesh.visible = S.boxes.alpha > 0.001 && S.boxes.rise > 0.001;

    hud.group.visible = S.hud.fields > 0.001;
    hud.fields.forEach((field, i) => {
      field.material.opacity = S.hud.fields * Math.min(1, fieldRead(S.hud.values, i) * 3);
    });
  };

  return { group, W, H, update, toBoard, entityTop, landedCount, fieldCenters: hud.fieldCenters, hud: hud.group, hudSize: hud.size };
};
