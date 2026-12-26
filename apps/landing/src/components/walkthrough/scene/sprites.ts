import * as THREE from "three";

import { createCanvas } from "./card";
import type { GroundPoint } from "./layout";
import { GLSL_OUTPUT_COLOR } from "./shaders";

// AoE2:DE sprites in the 3D scene. Each sprite is a quad that faces the camera,
// standing on its ground anchor (the frame's hotspot), at the game's own scale: a
// sprite pixel covers as much of the view as a screen pixel does in the game at the
// recorded zoom. Sprites draw back to front, like the game, and are tested against
// depth from a little in front of their anchor, so terrain never cuts their base but
// objects in front of the world (the mind) still hide them.

export type SpriteMeta = { size: [number, number]; sprites: Record<string, number[][]> };

export type SpriteHandle = {
  anchor: THREE.Vector3;
  /** Sprite name in the atlas and the frame to show. */
  name: string;
  frame: number;
  tint: THREE.Color;
  alpha: number;
  visible: boolean;
};

/** Most sprites one layer draws. */
const DEFAULT_CAPACITY = 1200;
/** Width of the atlas copy that `hit` reads, px. */
const HIT_MAP_WIDTH = 1024;
/** Alpha (0..255) from which a pixel belongs to the object: more than its baked shadow has. */
const SOLID = 190;
/** `pointsOf` takes every second pixel each way. */
const PIXEL_STEP = 2;
/** Directions in which `hit` looks around a point that is a near miss. */
const REACH_DIRECTIONS = 8;

/** Shared ground uniforms: the recorded frame's fog of war, where the frame shows the
 * map and drifting cloud shadows. */
export type Fog = {
  map: THREE.Texture;
  /** (frame width, frame height, tile width) in px. */
  frame: THREE.Vector3;
  /** Top and bottom of the map area in the frame (resource bar and panel excluded), px. */
  play: THREE.Vector2;
  time: { value: number };
};

export type FogUniforms = {
  uFog: { value: THREE.Texture };
  uFrame: { value: THREE.Vector3 };
  uPlay: { value: THREE.Vector2 };
  uTime: { value: number };
};

/** A point of the view, for `hit`. */
export type ViewPoint = {
  /** Normalised device coordinates. */
  x: number;
  y: number;
  /** CSS px that count as a near miss, and the view's height in CSS px. */
  reach: number;
  height: number;
};

/** A solid pixel of a sprite: right and up of its anchor on screen, tiles, and how light it is, 0..1. */
export type SpritePoint = { x: number; y: number; light: number };

export type SpriteLayer = {
  mesh: THREE.Mesh;
  /** Places a sprite; past the layer's capacity the handle is returned but never drawn. */
  add: (name: string, x: number, y: number, z: number, frame?: number) => SpriteHandle;
  /** Writes the visible sprites, farthest first, into the instance buffers. */
  update: (camera: THREE.Camera, light: number) => void;
  /** The front sprite drawn at this point, among those `accepts` takes. */
  hit: (camera: THREE.Camera, point: ViewPoint, accepts: (handle: SpriteHandle) => boolean) => SpriteHandle | null;
  /** How far a sprite reaches over its anchor on screen, in tiles. */
  heightOf: (name: string) => number;
  /** The solid pixels of a sprite, or of a group of the same one, in no order. */
  pointsOf: (name: string, group?: readonly GroundPoint[]) => SpritePoint[];
};

/** `time` is shared by reference, so one write moves every ground material. */
export const fogUniforms = (fog: Fog): FogUniforms => ({
  uFog: { value: fog.map },
  uFrame: { value: fog.frame },
  uPlay: { value: fog.play },
  uTime: fog.time,
});

/** GLSL for ground points: the fog of war, the map edge and cloud shadows. */
export const FOG_GLSL = /* glsl */ `
  uniform sampler2D uFog;
  uniform vec3 uFrame;
  uniform vec2 uPlay;
  uniform float uTime;
  vec2 framePx(vec3 p) {
    return vec2(uFrame.x * 0.5 + (p.x - p.z) * uFrame.z * 0.5, uFrame.y * 0.5 + (p.x + p.z) * uFrame.z * 0.25);
  }
  float fogAt(vec3 p) {
    vec2 s = framePx(p);
    float lit = texture2D(uFog, vec2(s.x / uFrame.x, 1.0 - s.y / uFrame.y)).r;
    // Grass within 15% of the brightest counts as in full view.
    return max(pow(clamp(lit / 0.85, 0.0, 1.0), 1.4), 0.04);
  }
  float hash21(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float vnoise(vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), f.x), mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), f.x), f.y);
  }
  // 1 inside the map, 0 past its edge. The edge is ragged, like the border of explored
  // ground.
  float mapEdge(vec3 p) {
    vec2 s = framePx(p);
    float e = min(min(s.x, uFrame.x - s.x), min(s.y - uPlay.x, uPlay.y - s.y)) / uFrame.z;
    float n = vnoise(p.xz * 0.45) * 1.6 + vnoise(p.xz * 1.7 + 7.0) * 0.6;
    return smoothstep(-0.5, 1.6, e + n - 1.1);
  }
  // Slow cloud shadows drifting over the map.
  float clouds(vec3 p) {
    vec2 q = p.xz * 0.06 + uTime * vec2(0.016, 0.007);
    float n = vnoise(q) * 0.65 + vnoise(q * 2.3 + 5.0) * 0.35;
    return 1.0 - 0.17 * smoothstep(0.48, 0.78, n);
  }
`;

type SpriteAttributes = {
  geometry: THREE.InstancedBufferGeometry;
  aAnchor: THREE.InstancedBufferAttribute;
  aRect: THREE.InstancedBufferAttribute;
  aPivot: THREE.InstancedBufferAttribute;
  aTint: THREE.InstancedBufferAttribute;
};

type SpriteUniforms = FogUniforms & {
  uAtlas: { value: THREE.Texture };
  uAtlasSize: { value: THREE.Vector2 };
  uScale: { value: number };
  uLight: { value: number };
};

/** A sprite queued for drawing, with its view depth; reused from frame to frame. */
type DepthEntry = { handle: SpriteHandle; depth: number };

const prepareAtlas = (atlas: THREE.Texture): void => {
  atlas.flipY = false;
  atlas.colorSpace = THREE.SRGBColorSpace;
  atlas.generateMipmaps = true;
  atlas.minFilter = THREE.LinearMipmapLinearFilter;
  atlas.needsUpdate = true;
};

/** A unit quad anchored at its bottom-left corner, instanced with per-sprite buffers. */
const createSpriteGeometry = (capacity: number): SpriteAttributes => {
  const quad = new THREE.PlaneGeometry(1, 1);

  quad.translate(0.5, 0.5, 0);

  const geometry = new THREE.InstancedBufferGeometry();

  geometry.index = quad.index;
  geometry.setAttribute("position", quad.getAttribute("position"));

  const aAnchor = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 3), 3);
  const aRect = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);
  const aPivot = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 2), 2);
  const aTint = new THREE.InstancedBufferAttribute(new Float32Array(capacity * 4), 4);

  for (const a of [aAnchor, aRect, aPivot, aTint]) {
    a.setUsage(THREE.DynamicDrawUsage);
  }

  geometry.setAttribute("aAnchor", aAnchor);
  geometry.setAttribute("aRect", aRect);
  geometry.setAttribute("aPivot", aPivot);
  geometry.setAttribute("aTint", aTint);
  geometry.instanceCount = 0;

  return { geometry, aAnchor, aRect, aPivot, aTint };
};

const createSpriteMaterial = (uniforms: SpriteUniforms): THREE.ShaderMaterial =>
  new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthWrite: false,
    vertexShader: /* glsl */ `
      ${FOG_GLSL}
      uniform vec2 uAtlasSize;
      uniform float uScale;
      attribute vec3 aAnchor;
      attribute vec4 aRect;
      attribute vec2 aPivot;
      attribute vec4 aTint;
      varying vec2 vUv;
      varying vec4 vTint;
      varying float vFog;
      varying float vEdge;
      void main() {
        vFog = fogAt(aAnchor) * clouds(aAnchor);
        vEdge = mapEdge(aAnchor);
        // Sprite pixel of this corner, y down from the top of the sprite.
        vec2 px = vec2(position.x * aRect.z, (1.0 - position.y) * aRect.w);
        vec2 offset = vec2(px.x - aPivot.x, aPivot.y - px.y) * uScale;
        vec4 view = modelViewMatrix * vec4(aAnchor, 1.0);
        vec4 clipAnchor = projectionMatrix * vec4(view.xyz + vec3(0.0, 0.0, 4.0), 1.0);
        vec4 clip = projectionMatrix * vec4(view.xy + offset, view.z, 1.0);
        // Depth from 4 units in front of the anchor, shared by the whole quad.
        clip.z = clipAnchor.z / clipAnchor.w * clip.w;
        gl_Position = clip;
        vUv = (aRect.xy + px) / uAtlasSize;
        vTint = aTint;
      }
    `,
    fragmentShader: /* glsl */ `
      uniform sampler2D uAtlas;
      uniform float uLight;
      varying vec2 vUv;
      varying vec4 vTint;
      varying float vFog;
      varying float vEdge;
      void main() {
        vec4 c = texture2D(uAtlas, vUv);
        if (c.a < 0.01 || vEdge < 0.01) discard;
        gl_FragColor = vec4(c.rgb * vTint.rgb * uLight * vFog, c.a * vTint.a * vEdge);
        ${GLSL_OUTPUT_COLOR}
      }
    `,
  });

type HitMap = { alpha: Uint8Array; width: number; height: number; scale: number };

/** The atlas's alpha at reduced size, for hit tests on the CPU. */
const createHitMap = (atlas: THREE.Texture, meta: SpriteMeta): HitMap | null => {
  const image: unknown = atlas.image;

  if (!(image instanceof HTMLImageElement)) {
    return null;
  }

  const scale = HIT_MAP_WIDTH / meta.size[0];
  const width = HIT_MAP_WIDTH;
  const height = Math.round(meta.size[1] * scale);
  const [canvas, context] = createCanvas(width, height);

  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  const pixels = context.getImageData(0, 0, width, height).data;
  const alpha = Uint8Array.from({ length: width * height }, (_, i) => pixels[i * 4 + 3]);

  return { alpha, width, height, scale };
};

/** Whether the sprite with this atlas rect has a solid pixel at (x, y), sprite px from its top-left. */
const isSolid = (map: HitMap, rect: readonly number[], x: number, y: number): boolean => {
  if (x < 0 || y < 0 || x >= rect[2] || y >= rect[3]) {
    return false;
  }

  const column = Math.min(map.width - 1, Math.floor((rect[0] + x) * map.scale));
  const row = Math.min(map.height - 1, Math.floor((rect[1] + y) * map.scale));

  return map.alpha[row * map.width + column] >= SOLID;
};

/** The solid pixels of the sprite with this atlas rect, from its anchor, sprite px. */
const solidPixels = (atlas: THREE.Texture, meta: SpriteMeta, rect: readonly number[]): SpritePoint[] => {
  const image: unknown = atlas.image;

  if (!(image instanceof HTMLImageElement) || rect.length === 0) {
    return [];
  }

  const [left, top, width, height, anchorX, anchorY] = rect;
  // The rects are in the full atlas's px; phones load a half-size copy.
  const scale = image.naturalWidth / meta.size[0];
  const columns = Math.floor(width / PIXEL_STEP);
  const rows = Math.floor(height / PIXEL_STEP);
  const [, context] = createCanvas(columns, rows);

  context.drawImage(image, left * scale, top * scale, width * scale, height * scale, 0, 0, columns, rows);

  const { data } = context.getImageData(0, 0, columns, rows);

  return Array.from({ length: columns * rows }, (_, i) => i).flatMap((i) => {
    if (data[i * 4 + 3] < SOLID) {
      return [];
    }

    const light = Math.max(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]) / 255;

    return [{ x: ((i % columns) + 0.5) * PIXEL_STEP - anchorX, y: anchorY - (Math.floor(i / columns) + 0.5) * PIXEL_STEP, light: THREE.MathUtils.smoothstep(light, 0.2, 0.8) }];
  });
};

export const createSpriteLayer = (atlas: THREE.Texture, meta: SpriteMeta, worldPerPixel: number, fog: Fog, capacity = DEFAULT_CAPACITY): SpriteLayer => {
  prepareAtlas(atlas);

  const { geometry, aAnchor, aRect, aPivot, aTint } = createSpriteGeometry(capacity);
  const uniforms: SpriteUniforms = {
    uAtlas: { value: atlas },
    uAtlasSize: { value: new THREE.Vector2(meta.size[0], meta.size[1]) },
    uScale: { value: worldPerPixel },
    uLight: { value: 1 },
    ...fogUniforms(fog),
  };
  const mesh = new THREE.Mesh(geometry, createSpriteMaterial(uniforms));

  mesh.frustumCulled = false;
  mesh.renderOrder = 1;

  const handles: SpriteHandle[] = [];
  const frames = (name: string): number[][] => meta.sprites[name] ?? [];

  const rectOf = (handle: SpriteHandle): number[] | undefined => {
    const list = frames(handle.name);

    return list.at(Math.max(0, Math.floor(handle.frame)) % Math.max(1, list.length));
  };

  const add = (name: string, x: number, y: number, z: number, frame = 0): SpriteHandle => {
    const handle: SpriteHandle = {
      anchor: new THREE.Vector3(x, y, z),
      name,
      frame,
      tint: new THREE.Color(1, 1, 1),
      alpha: 1,
      visible: true,
    };

    if (handles.length < capacity) {
      handles.push(handle);
    }

    return handle;
  };

  const view = new THREE.Vector3();
  const pool: DepthEntry[] = [];
  const order: DepthEntry[] = [];
  const byDepth = (a: DepthEntry, b: DepthEntry): number => a.depth - b.depth;

  const sortVisible = (camera: THREE.Camera): void => {
    order.length = 0;

    for (const handle of handles) {
      if (!handle.visible || handle.alpha <= 0.001) {
        continue;
      }

      view.copy(handle.anchor).applyMatrix4(camera.matrixWorldInverse);

      const entry = (pool[order.length] ??= { handle, depth: 0 });

      entry.handle = handle;
      entry.depth = view.z;
      order.push(entry);
    }

    order.sort(byDepth);
  };

  const update = (camera: THREE.Camera, light: number): void => {
    uniforms.uLight.value = light;
    sortVisible(camera);

    let count = 0;

    for (const { handle } of order) {
      const rect = rectOf(handle);

      if (!rect) {
        continue;
      }

      aAnchor.setXYZ(count, handle.anchor.x, handle.anchor.y, handle.anchor.z);
      aRect.setXYZW(count, rect[0], rect[1], rect[2], rect[3]);
      aPivot.setXY(count, rect[4], rect[5]);
      aTint.setXYZW(count, handle.tint.r, handle.tint.g, handle.tint.b, handle.alpha);
      count++;
    }

    geometry.instanceCount = count;

    for (const a of [aAnchor, aRect, aPivot, aTint]) {
      a.clearUpdateRanges();
      a.addUpdateRange(0, count * a.itemSize);
      a.needsUpdate = true;
    }
  };

  let hitMap: HitMap | null = null;

  /** Whether the sprite is drawn at this point or within its reach: the vertex shader's maths, turned round. */
  const isAt = (map: HitMap, handle: SpriteHandle, camera: THREE.Camera, point: ViewPoint): boolean => {
    const rect = rectOf(handle);

    if (!rect) {
      return false;
    }

    view.copy(handle.anchor).applyMatrix4(camera.matrixWorldInverse);

    // The point on the sprite's plane, in view space, then in sprite px.
    const p = camera.projectionMatrix.elements;
    const depth = -view.z;
    const x = ((point.x + p[8]) * depth) / p[0];
    const y = ((point.y + p[9]) * depth) / p[5];
    const px = rect[4] + (x - view.x) / worldPerPixel;
    const py = rect[5] - (y - view.y) / worldPerPixel;

    if (isSolid(map, rect, px, py)) {
      return true;
    }

    const reach = (((point.reach * 2) / point.height) * depth) / p[5] / worldPerPixel;

    if (reach <= 0) {
      return false;
    }

    return Array.from({ length: REACH_DIRECTIONS }, (_, k) => (k / REACH_DIRECTIONS) * Math.PI * 2).some(
      (angle) =>
        isSolid(map, rect, px + Math.cos(angle) * reach, py + Math.sin(angle) * reach) ||
        isSolid(map, rect, px + (Math.cos(angle) * reach) / 2, py + (Math.sin(angle) * reach) / 2),
    );
  };

  const hit = (camera: THREE.Camera, point: ViewPoint, accepts: (handle: SpriteHandle) => boolean): SpriteHandle | null => {
    hitMap ??= createHitMap(atlas, meta);

    if (!hitMap) {
      return null;
    }

    const map = hitMap;

    return order.findLast(({ handle }) => accepts(handle) && isAt(map, handle, camera, point))?.handle ?? null;
  };

  const heightOf = (name: string): number => (frames(name).at(0)?.[5] ?? 0) * worldPerPixel;

  const pointsOf = (name: string, group: readonly GroundPoint[] = [{ x: 0, z: 0 }]): SpritePoint[] => {
    const pixels = solidPixels(atlas, meta, frames(name).at(0) ?? []);

    // The ground as the game's camera shows it: a tile is half as high as it is wide.
    return group.flatMap(({ x, z }) =>
      pixels.map((p) => ({ x: p.x * worldPerPixel + (x - z) * Math.SQRT1_2, y: p.y * worldPerPixel - (x + z) * Math.SQRT1_2 * 0.5, light: p.light })),
    );
  };

  return { mesh, add, update, hit, heightOf, pointsOf };
};
