import * as THREE from "three";

import { GLSL_OUTPUT_COLOR, GLSL_POINT_SIZE } from "./shaders";
import type { SpritePoint } from "./sprites";
import type { SceneState } from "./timeline";

// Decide: what the policy imagines, in points of light. They rise from the published plate
// and draw every listed action where it would happen, from the game's own pictures. The
// readings break the impossible ones. Then the points go where the probability is: those of
// the weak actions fly over to the picked one.

const COUNT = 9000;
const COUNT_SMALL = 4500;
/** The smallest picture still gets this share of the largest one's points. */
const LEAST_SHARE = 0.025;

export type Idea = {
  /** The points of its picture, from its foot, tiles. */
  picture: readonly SpritePoint[];
  foot: THREE.Vector3;
  /** Its share of the probability; null when the frame rules it out. */
  share: number | null;
};

export type Vision = {
  points: THREE.Points;
  /** `out`: how far each idea is ruled out, 0..1; 0 for a possible one. */
  update: (decide: SceneState["decide"], out: readonly number[], time: number, halfPixels: number) => void;
};

type VisionParts = {
  ideas: readonly Idea[];
  /** The plate the points come from. */
  plate: THREE.Object3D;
  plateSize: THREE.Vector2;
  small: boolean;
};

/** A repeatable value in 0..1 for point `i`, channel `k`. */
const seedOf = (i: number, k: number): number => {
  const s = Math.sin((i + 1) * 12.9898 + k * 78.233) * 43758.5453;

  return s - Math.floor(s);
};

/** Points per idea before the decision: by the size of its picture. */
const allot = (ideas: readonly Idea[], count: number): number[] => {
  const largest = Math.max(...ideas.map(({ picture }) => picture.length));
  const weights = ideas.map(({ picture }) => Math.max(LEAST_SHARE, picture.length / largest));
  const total = weights.reduce((sum, weight) => sum + weight, 0);

  return weights.map((weight) => Math.floor((weight / total) * count));
};

/** Where each point starts and ends, as indexes of ideas. */
const route = (ideas: readonly Idea[], winner: number, count: number): { from: number; to: number }[] => {
  const starts = allot(ideas, count);
  const possible = starts.reduce((sum, n, i) => (ideas[i].share === null ? sum : sum + n), 0);

  return starts.flatMap((n, from) => {
    const { share } = ideas[from];
    const stay = share === null ? n : Math.round(share * possible);

    return Array.from({ length: n }, (_, k) => ({ from, to: k < stay ? from : winner }));
  });
};

export const createVision = ({ ideas, plate, plateSize, small }: VisionParts): Vision => {
  const winner = ideas.reduce((best, { share }, i) => ((share ?? 0) > (ideas[best].share ?? 0) ? i : best), 0);
  const routes = route(ideas, winner, small ? COUNT_SMALL : COUNT);
  const pointOf = (idea: number, i: number, channel: number): SpritePoint => {
    const { picture } = ideas[idea];

    return picture[Math.floor(seedOf(i, channel) * picture.length)];
  };
  const starts = routes.map(({ from }, i) => pointOf(from, i, 4));
  // A point that stays keeps its place in the picture.
  const ends = routes.map(({ from, to }, i) => (from === to ? starts[i] : pointOf(to, i, 5)));

  const geometry = new THREE.BufferGeometry();
  const attribute = (name: string, size: number, values: number[]): void => {
    geometry.setAttribute(name, new THREE.Float32BufferAttribute(values, size));
  };

  attribute("position", 3, routes.flatMap(({ from }) => ideas[from].foot.toArray()));
  attribute("aEnd", 3, routes.flatMap(({ to }) => ideas[to].foot.toArray()));
  attribute("aOffset", 4, starts.flatMap((s, i) => [s.x, s.y, ends[i].x, ends[i].y]));
  attribute("aLight", 2, starts.flatMap((s, i) => [s.light, ends[i].light]));
  attribute("aSeed", 4, routes.flatMap((_, i) => [0, 1, 2, 3].map((k) => seedOf(i, k))));
  attribute("aIdea", 1, routes.map(({ from }) => from));
  attribute("aWins", 1, routes.map(({ to }) => (to === winner ? 1 : 0)));

  const uniforms = {
    uTime: { value: 0 },
    uOn: { value: 0 },
    uGather: { value: 0 },
    uPour: { value: 0 },
    uPick: { value: 0 },
    uHalfPixels: { value: 1 },
    uPlate: { value: plate.matrixWorld },
    uPlateSize: { value: plateSize },
    uOut: { value: ideas.map(() => 0) },
    uPossible: { value: ideas.map(({ share }) => (share === null ? 0 : 1)) },
  };
  const points = new THREE.Points(
    geometry,
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: /* glsl */ `
        uniform float uTime, uOn, uGather, uPour, uPick, uHalfPixels;
        uniform mat4 uPlate;
        uniform vec2 uPlateSize;
        uniform float uOut[${ideas.length}];
        uniform float uPossible[${ideas.length}];
        attribute vec3 aEnd;
        attribute vec2 aLight;
        attribute vec4 aOffset, aSeed;
        attribute float aIdea, aWins;
        varying vec3 vColor;
        varying float vAlpha;
        ${GLSL_POINT_SIZE}
        float ease(float t) { return t * t * (3.0 - 2.0 * t); }
        vec3 bend(vec3 a, vec3 m, vec3 b, float t) { return mix(mix(a, m, t), mix(m, b, t), t); }
        void main() {
          int idea = int(aIdea + 0.5);
          float gone = uOut[idea];

          // The two pictures face the camera, as the game's sprites do.
          vec3 start = (viewMatrix * vec4(position, 1.0)).xyz + vec3(aOffset.xy, 0.0);
          vec3 end = (viewMatrix * vec4(aEnd, 1.0)).xyz + vec3(aOffset.zw, 0.0);

          // Out of the plate.
          float g = clamp(uGather * 1.7 - aSeed.z * 0.7, 0.0, 1.0);
          vec3 source = (viewMatrix * uPlate * vec4((aSeed.xy - 0.5) * uPlateSize, 0.0, 1.0)).xyz;
          vec3 over = mix(source, start, 0.5) + vec3((aSeed.x - 0.5) * 6.0, 2.0 + 3.0 * aSeed.w, 0.0);
          vec3 p = bend(source, over, start, ease(g));

          // Over to where the probability is.
          float t = clamp(uPour * 1.7 - aSeed.z * 0.7, 0.0, 1.0);
          float moves = step(0.01, distance(position, aEnd));
          float flight = moves * 4.0 * t * (1.0 - t);
          vec3 arc = mix(start, end, 0.5) + vec3((aSeed.x - 0.5) * 2.0, 2.5 + 3.5 * aSeed.w, 0.0);
          p = bend(p, mix(p, arc, moves), mix(p, end, moves), ease(t));

          // An idea is never quite still, and a ruled-out one falls apart.
          float unsure = 0.03 + 0.05 * (1.0 - uPour);
          vec2 wander = vec2(sin(uTime * (1.1 + aSeed.x) + aSeed.y * 40.0), cos(uTime * (0.9 + aSeed.y) + aSeed.x * 40.0));
          p.xy += wander * unsure;
          p.xy += gone * gone * vec2((aSeed.x - 0.5) * 3.0, -1.5 * aSeed.w - 0.5);

          // The policy goes over its options, one after the other, until it has decided.
          float turn = fract(uTime * 0.22 - aIdea / ${ideas.length.toFixed(1)});
          float look = smoothstep(0.0, 0.05, turn) * (1.0 - smoothstep(0.05, 0.3, turn)) * uPossible[idea] * (1.0 - uPour);

          // The light and dark of the picture; plain light on the way.
          float light = mix(mix(aLight.x, aLight.y, moves * t), 0.6, max(flight, 1.0 - g));
          vec3 thought = mix(vec3(0.03, 0.09, 0.28), vec3(0.6, 1.4, 2.4), light);
          vColor = mix(thought, vec3(1.6, 0.24, 0.34) * (0.3 + light), smoothstep(0.0, 0.25, gone));
          vColor *= 1.0 + 1.2 * look + 0.5 * flight;

          vAlpha = uOn * smoothstep(0.0, 0.1, g) * (1.0 - smoothstep(0.3, 1.0, gone)) * 0.7;
          // Dense enough in the picked picture; a glimmer is left once it is certain.
          vAlpha *= mix(1.0 - uPick, mix(1.0, 0.45, t * uPour) * mix(1.0, 0.3, uPick), aWins);

          gl_Position = projectionMatrix * vec4(p, 1.0);
          gl_PointSize = pointSize(0.075 + 0.05 * aSeed.x + 0.05 * flight, gl_Position.w, uHalfPixels);
        }
      `,
      fragmentShader: /* glsl */ `
        varying vec3 vColor;
        varying float vAlpha;
        void main() {
          gl_FragColor = vec4(vColor, smoothstep(0.5, 0.1, length(gl_PointCoord - 0.5)) * vAlpha);
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  points.frustumCulled = false;
  points.renderOrder = 6;

  const update: Vision["update"] = ({ on, gather, score, pick }, out, time, halfPixels) => {
    points.visible = on > 0.001 && gather > 0.001;
    uniforms.uTime.value = time;
    uniforms.uOn.value = on;
    uniforms.uGather.value = gather;
    uniforms.uPour.value = score;
    uniforms.uPick.value = pick;
    uniforms.uHalfPixels.value = halfPixels;
    uniforms.uOut.value = [...out];
  };

  return { points, update };
};
