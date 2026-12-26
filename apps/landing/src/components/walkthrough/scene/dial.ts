import * as THREE from "three";

import { POLICY_ANSWER } from "../chapters";
import { fatSegments, lineMaterial } from "./lines";
import { GLSL_UV_VERTEX } from "./shaders";

// Decide: the policy as a dial. A comet runs round it while the policy reads the frame;
// then an arc fills clockwise from the top to the confidence of its answer, past the
// mark below which the agent would normally use its fallback rule.

const CIRCLE_SEGMENTS = 128;
const TICKS = 36;
const TICK_INNER_RADIUS = 1.1;
const LIMIT_INNER_RADIUS = 0.86;
const LIMIT_OUTER_RADIUS = 1.3;
/** Comet speed, radians per second. */
const COMET_SPEED = 2.4;
/** Comet arc length, radians. */
const COMET_ARC = Math.PI * 0.9;
/** Longest step the comet takes in one frame, seconds, so a stalled tab does not jump it. */
const MAX_FRAME_STEP = 0.1;
/** The full arc covers far more of the dial than the comet, so it burns lower. */
const FILL_STRENGTH = 0.42;
const BLUE = new THREE.Color(0.55, 1.35, 3.0);
const AMBER = new THREE.Color(2.6, 1.55, 0.45);

export type DialState = {
  on: number;
  /** Fills the arc to the policy's confidence. */
  score: number;
  /** The answer is taken: the dial flares once. */
  pick: number;
};

export type Dial = {
  group: THREE.Group;
  update: (s: DialState, time: number) => void;
};

/** The angle of `share` of a full turn, clockwise from the top. */
export const dialAngle = (share: number): number => Math.PI / 2 - share * Math.PI * 2;

/** A unit circle as segments. */
const circleSegments = (): number[] => {
  const circle: number[] = [];

  for (let k = 0; k < CIRCLE_SEGMENTS; k++) {
    const a = (k / CIRCLE_SEGMENTS) * Math.PI * 2;
    const b = ((k + 1) / CIRCLE_SEGMENTS) * Math.PI * 2;

    circle.push(Math.cos(a), Math.sin(a), 0, Math.cos(b), Math.sin(b), 0);
  }

  return circle;
};

/** A stroke across the circle at `angle`, between two radii. */
const radialSegment = (angle: number, inner: number, outer: number): number[] => [
  Math.cos(angle) * inner,
  Math.sin(angle) * inner,
  0,
  Math.cos(angle) * outer,
  Math.sin(angle) * outer,
  0,
];

/** Dial ticks just outside the unit circle; every quarter turn gets a long one. */
const tickSegments = (): number[] =>
  Array.from({ length: TICKS }, (_, k) => {
    const isQuarter = k % (TICKS / 4) === 0;

    return radialSegment(dialAngle(k / TICKS), TICK_INNER_RADIUS, isQuarter ? 1.24 : 1.16);
  }).flat();

type ArcUniforms = { uColor: { value: THREE.Color }; uOpacity: { value: number }; uFill: { value: number }; uTail: { value: number } };

/** An arc shown up to `uFill` of its length; `uTail` 1 fades it towards its start, like a comet. */
const createArc = (length: number, thickness: number): { mesh: THREE.Mesh; uniforms: ArcUniforms } => {
  const uniforms: ArcUniforms = { uColor: { value: BLUE.clone() }, uOpacity: { value: 0 }, uFill: { value: 1 }, uTail: { value: 0 } };
  const mesh = new THREE.Mesh(
    new THREE.TorusGeometry(1, thickness, 8, 128, length),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: GLSL_UV_VERTEX,
      fragmentShader: /* glsl */ `
        uniform vec3 uColor;
        uniform float uOpacity, uFill, uTail;
        varying vec2 vUv;
        void main() {
          if (vUv.x > uFill) discard;
          float tail = mix(0.75, pow(vUv.x, 2.2), uTail);
          gl_FragColor = vec4(uColor * (0.4 + 1.2 * tail), tail * uOpacity);
        }
      `,
    }),
  );

  return { mesh, uniforms };
};

export const createDial = (): Dial => {
  const group = new THREE.Group();
  const track = lineMaterial({ color: BLUE.clone().multiplyScalar(0.45), width: 1.25, opacity: 0 });
  const ticks = lineMaterial({ color: BLUE.clone().multiplyScalar(0.6), width: 1.25, opacity: 0 });
  const limit = lineMaterial({ color: AMBER, width: 2, opacity: 0 });
  const limitSegment = radialSegment(dialAngle(POLICY_ANSWER.limit), LIMIT_INNER_RADIUS, LIMIT_OUTER_RADIUS);

  group.add(fatSegments(circleSegments(), track), fatSegments(tickSegments(), ticks), fatSegments(limitSegment, limit));

  const comet = createArc(COMET_ARC, 0.03);

  comet.uniforms.uTail.value = 1;

  // The torus runs counter-clockwise from +x. Turned over about the diagonal it runs
  // clockwise from the top.
  const fill = createArc(Math.PI * 2, 0.045);

  fill.mesh.rotation.set(Math.PI, 0, Math.PI / 2, "ZXY");
  group.add(comet.mesh, fill.mesh);

  let last = 0;

  const update = (s: DialState, time: number): void => {
    const step = THREE.MathUtils.clamp(time - last, 0, MAX_FRAME_STEP);

    last = time;
    group.visible = s.on > 0.001;

    // The comet runs clockwise too, so it turns against its own direction of travel.
    comet.mesh.rotation.z -= step * COMET_SPEED;
    comet.mesh.scale.y = -1;
    comet.uniforms.uOpacity.value = s.on * (1 - THREE.MathUtils.smoothstep(s.score, 0, 0.25));

    // One flare as the answer is taken.
    const flare = 1 + 4 * s.pick * (1 - s.pick);

    fill.uniforms.uFill.value = POLICY_ANSWER.confidence * s.score;
    fill.uniforms.uOpacity.value = s.on * Math.min(1, s.score * 6) * FILL_STRENGTH * flare;

    track.opacity = s.on * 0.8;
    ticks.opacity = s.on * 0.65;
    limit.opacity = s.on * THREE.MathUtils.smoothstep(s.score, 0, 0.3);
  };

  return { group, update };
};
