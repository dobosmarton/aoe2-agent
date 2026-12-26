import * as THREE from "three";

import type { Board } from "./board";
import { GLSL_OUTPUT_COLOR, GLSL_POINT_SIZE } from "./shaders";
import type { SceneState } from "./timeline";
import type { TurnData } from "./types";

// Publish chapter: a light accent under the sheets. Sparks leave every detection and
// every HUD field and gather where the Perception plate seals.

const SPARKS_PER_SOURCE = 2;

export type Flow = {
  /** The sparks, in board coordinates. */
  object: THREE.Points;
  update: (S: SceneState, halfPixels: number) => void;
};

/** Where sparks start: every detection's centre and every HUD field, in board coordinates. */
const sparkSources = (data: TurnData, board: Board): THREE.Vector3[] => [
  ...data.entities.map((e) => {
    const c = board.toBoard(e.x + e.w / 2, e.y + e.h / 2);

    return new THREE.Vector3(c.x, c.y, 0.25);
  }),
  ...Object.values(board.fieldCenters).map((center) => center.clone().add(board.hud.position)),
];

const sparkGeometry = (sources: readonly THREE.Vector3[]): THREE.BufferGeometry => {
  const count = sources.length * SPARKS_PER_SOURCE;
  const aStart = new Float32Array(count * 3);
  const aSeed = new Float32Array(count * 2);

  sources.forEach((s, i) => {
    for (let k = 0; k < SPARKS_PER_SOURCE; k++) {
      const spark = i * SPARKS_PER_SOURCE + k;

      aStart.set([s.x, s.y, s.z], spark * 3);
      aSeed.set([((spark * 7919) % 1000) / 1000, ((spark * 104729) % 1000) / 1000], spark * 2);
    }
  });

  const geometry = new THREE.BufferGeometry();

  geometry.setAttribute("position", new THREE.BufferAttribute(aStart, 3));
  geometry.setAttribute("aSeed", new THREE.BufferAttribute(aSeed, 2));

  return geometry;
};

export const createFlow = (data: TurnData, board: Board, cardPosition: THREE.Vector3): Flow => {
  const uniforms = {
    uT: { value: 0 },
    uOn: { value: 0 },
    uEnd: { value: cardPosition },
    uHalfPixels: { value: 1 },
  };
  const points = new THREE.Points(
    sparkGeometry(sparkSources(data, board)),
    new THREE.ShaderMaterial({
      uniforms,
      transparent: true,
      depthTest: false,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      vertexShader: /* glsl */ `
        uniform float uT, uHalfPixels;
        uniform vec3 uEnd;
        attribute vec2 aSeed;
        varying float vAlpha;
        ${GLSL_POINT_SIZE}
        void main() {
          float t = clamp((uT * 1.5 - aSeed.x * 0.5), 0.0, 1.0);
          float e = t * t * (3.0 - 2.0 * t);
          vec3 mid = mix(position, uEnd, 0.5) + vec3((aSeed.y - 0.5) * 3.0, 0.0, 2.5 + aSeed.y * 1.5);
          vec3 p = mix(mix(position, mid, e), mix(mid, uEnd, e), e);
          vAlpha = smoothstep(0.0, 0.08, t) * (1.0 - smoothstep(0.88, 1.0, t));
          vec4 mv = modelViewMatrix * vec4(p, 1.0);
          gl_Position = projectionMatrix * mv;
          gl_PointSize = pointSize(0.16 + aSeed.y * 0.16, gl_Position.w, uHalfPixels);
        }
      `,
      fragmentShader: /* glsl */ `
        uniform float uOn;
        varying float vAlpha;
        void main() {
          float d = length(gl_PointCoord - 0.5);
          float a = smoothstep(0.5, 0.0, d);
          gl_FragColor = vec4(vec3(0.55, 0.8, 1.8) * 2.0 * a, a * vAlpha * uOn);
          ${GLSL_OUTPUT_COLOR}
        }
      `,
    }),
  );

  points.frustumCulled = false;
  points.renderOrder = 6;

  const update = (S: SceneState, halfPixels: number): void => {
    uniforms.uT.value = S.flow.t;
    uniforms.uOn.value = S.flow.on;
    uniforms.uHalfPixels.value = halfPixels;
    points.visible = S.flow.on > 0.001;
  };

  return { object: points, update };
};
