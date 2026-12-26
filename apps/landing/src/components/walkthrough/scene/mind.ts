import * as THREE from "three";

import type { Fact } from "../chapters";
import type { Board } from "./board";
import { DECIDE_PLATE } from "./decide";
import type { Labels } from "./labels";
import { createPublish } from "./publish";
import { GLSL_OUTPUT_COLOR } from "./shaders";
import { createStack } from "./stack";
import type { SceneState } from "./timeline";
import type { TurnData } from "./types";

// The mind: the agent's pipeline as objects in space, on the viewer's side of the
// village. Local units match the frame (16 wide); +x runs along the pipeline, +z towards
// the viewer. The frame itself is the board (board.ts), placed here by the scene.

export const MIND = {
  /** Where the frame stops: detection, the HUD, publishing. */
  slab: new THREE.Vector3(24, 0, 3),
  /** Where the Perception plate seals. */
  plate: new THREE.Vector3(35.5, 2.2, 7),
  decision: new THREE.Vector3(60, 0, 5),
};

/** Where the plate docks, above the catalog. */
const DOCK = MIND.decision.clone().add(DECIDE_PLATE);

const DUST_COUNT = 420;

/** A stable pseudo-random value in 0..1 for dust particle `i`, channel `k`. */
const hash01 = (i: number, k: number): number => {
  const s = Math.sin((i + 1) * 12.9898 + k * 78.233) * 43758.5453;

  return s - Math.floor(s);
};

type PointsUniforms = { uOn: { value: number }; uScale: { value: number } };

type Atmosphere = {
  group: THREE.Group;
  update: (on: number, time: number, scale: number) => void;
};

/** The plane through the village's centre, facing the game camera, in the mind's local frame. */
export type VillagePlane = {
  z: number;
  /** The frame's scale there: it covers exactly the ground it shows. */
  scale: number;
};

export type Mind = {
  group: THREE.Group;
  update: (S: SceneState, time: number, pointScale: number) => void;
  /** Writes the plate's line for `fact` in world coordinates. */
  factAt: (fact: Fact, out: THREE.Vector3) => THREE.Vector3;
};

/** Drifting dust in the mind's space. */
const createDust = (): { points: THREE.Points; uniforms: PointsUniforms & { uTime: { value: number } } } => {
  const dust = new Float32Array(DUST_COUNT * 3);
  const seed = new Float32Array(DUST_COUNT);

  for (let i = 0; i < DUST_COUNT; i++) {
    dust.set([-6 + hash01(i, 1) * 80, -7 + hash01(i, 2) * 15, -6 + hash01(i, 3) * 20], i * 3);
    seed[i] = hash01(i, 4);
  }

  const geometry = new THREE.BufferGeometry();

  geometry.setAttribute("position", new THREE.BufferAttribute(dust, 3));
  geometry.setAttribute("aSeed", new THREE.BufferAttribute(seed, 1));

  const uniforms = { uTime: { value: 0 }, uOn: { value: 0 }, uScale: { value: 1 } };
  const points = new THREE.Points(
    geometry,
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: /* glsl */ `
        uniform float uTime, uScale;
        attribute float aSeed;
        varying float vA;
        void main() {
          vec3 p = position;
          p.y += sin(uTime * 0.15 + aSeed * 40.0) * 0.6;
          p.x += cos(uTime * 0.11 + aSeed * 23.0) * 0.5;
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_PointSize = uScale * (1.5 + aSeed * 2.5) / -mv.z;
          vA = 0.25 + 0.5 * aSeed;
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uOn;
        varying float vA;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          float a = smoothstep(0.5, 0.0, d) * vA * uOn;
          gl_FragColor = vec4(vec3(0.5, 0.7, 1.2) * a, a);
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  points.frustumCulled = false;

  return { points, uniforms };
};

/** A dotted floor below the pipeline, fading away from its axis. */
const createFloor = (): { points: THREE.Points; uniforms: PointsUniforms } => {
  const floor: number[] = [];

  for (let x = -6; x <= 74; x += 1.25) {
    for (let z = -8; z <= 16; z += 1.25) {
      floor.push(x, -7, z);
    }
  }

  const geometry = new THREE.BufferGeometry();

  geometry.setAttribute("position", new THREE.Float32BufferAttribute(floor, 3));

  const uniforms = { uOn: { value: 0 }, uScale: { value: 1 } };
  const points = new THREE.Points(
    geometry,
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      vertexShader: /* glsl */ `
        uniform float uScale;
        varying float vA;
        void main() {
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = max(1.0, uScale * 1.6 / -mv.z);
          vA = 1.0 - smoothstep(4.0, 12.0, abs(position.z - 4.0));
          gl_Position = projectionMatrix * mv;
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uOn;
        varying float vA;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          float a = smoothstep(0.5, 0.2, d) * vA * uOn * 0.22;
          gl_FragColor = vec4(vec3(0.45, 0.6, 1.0), a);
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  points.frustumCulled = false;

  return { points, uniforms };
};

/** Drifting dust in the mind's space and a dotted floor below it, for depth. */
const createAtmosphere = (): Atmosphere => {
  const group = new THREE.Group();
  const dust = createDust();
  const floor = createFloor();

  group.add(dust.points, floor.points);

  const update = (on: number, time: number, scale: number): void => {
    group.visible = on > 0.002;
    dust.uniforms.uTime.value = time;
    dust.uniforms.uOn.value = on;
    dust.uniforms.uScale.value = scale;
    floor.uniforms.uOn.value = on;
    floor.uniforms.uScale.value = scale;
  };

  return { group, update };
};

/** The plate's way from where it seals to its dock at the decision loops. */
const plateCurve = (): THREE.CatmullRomCurve3 =>
  new THREE.CatmullRomCurve3([MIND.plate.clone(), MIND.plate.clone().lerp(DOCK, 0.5).add(new THREE.Vector3(0, 0.8, 0.6)), DOCK.clone()]);

export const createMind = (data: TurnData, board: Board, frameTexture: THREE.Texture, labels: Labels, mono: string, village: VillagePlane): Mind => {
  const group = new THREE.Group();

  group.name = "mind";

  const stack = createStack(data, frameTexture, labels, board.W, board.H);

  group.add(stack.group);

  const publish = createPublish(data, mono, {
    W: board.W,
    H: board.H,
    hudCentre: board.hud.position.clone(),
    hudSize: board.hudSize,
  });

  group.add(publish.group);

  const plateWay = plateCurve();

  const atmosphere = createAtmosphere();

  group.add(atmosphere.group);

  const boardCentre = new THREE.Vector3();

  const update = (S: SceneState, time: number, pointScale: number): void => {
    // The frame's way: out of the village, to the station.
    boardCentre.set(0, 0, village.z).lerp(MIND.slab, S.slab.travel);
    board.group.position.copy(boardCentre);
    board.group.scale.setScalar(THREE.MathUtils.lerp(village.scale, 1, S.slab.travel));
    board.group.visible = S.slab.on > 0.001;

    // The detector unfolds from the frame, wherever that is on its way.
    stack.group.position.copy(boardCentre);
    stack.update(S.stack.on, S.stack.pulse);

    publish.update(
      { lift: S.sheets.lift, seal: S.sheets.seal, travel: S.card.travel, on: S.card.on, filter: S.decide.filter },
      { board: boardCentre, plate: MIND.plate, way: plateWay },
    );

    atmosphere.update(S.mind.space, time, pointScale);
  };

  return { group, update, factAt: publish.factAt };
};
