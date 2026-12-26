import * as THREE from "three";

import { GLSL_OUTPUT_COLOR } from "./shaders";
import { HEAD_FLOOR } from "./stack";

// Detection boxes drawn the way an overlay draws them: one quad per box, its outline
// computed per pixel (crisp and anti-aliased at any zoom), heavier corner brackets and
// a faint fill. Each box stands at a point on the ground and faces the camera, like the
// sprite it is drawn around.

/** Each box starts landing at `delay * LAND_DELAY_SPAN` of the landing progress and takes LAND_DURATION of it. */
export const LAND_DELAY_SPAN = 0.45;
export const LAND_DURATION = 0.55;

const BOX_FRAGMENT = /* glsl */ `
  uniform float uLine, uBracket, uFill;
  varying vec2 vUv;
  varying vec3 vColor;
  varying float vAlpha;
  void main() {
    // Distance to the nearest edge, in screen pixels.
    vec2 px = min(vUv, 1.0 - vUv) / max(fwidth(vUv), vec2(1e-5));
    float edge = min(px.x, px.y);
    float line = 1.0 - smoothstep(uLine - 0.6, uLine + 0.6, edge);
    // Corner brackets: thicker along the first quarter of each side.
    vec2 corner = step(min(vUv, 1.0 - vUv), vec2(0.24));
    float arm = corner.x * corner.y;
    float bracket = arm * (1.0 - smoothstep(uBracket - 0.6, uBracket + 0.6, edge));
    float a = max(max(line * 0.75, bracket), uFill);
    vec3 c = vColor * (1.0 + bracket * 0.6);
    gl_FragColor = vec4(c, a * vAlpha);
    if (gl_FragColor.a < 0.004) discard;
    ${GLSL_OUTPUT_COLOR}
  }
`;

/** Outline and corner-bracket widths in screen pixels; fill as an opacity. */
const LINE = 1.25;
const BRACKET = 2.4;
const FILL = 0.06;
const GLOW = 1.8;
/** A box's size as a cell of the head, in tiles. */
const CELL = 0.8;

const quadGeometry = (count: number): THREE.InstancedBufferGeometry => {
  const quad = new THREE.PlaneGeometry(1, 1);
  const geometry = new THREE.InstancedBufferGeometry();

  geometry.index = quad.index;
  geometry.setAttribute("position", quad.getAttribute("position"));
  geometry.setAttribute("uv", quad.getAttribute("uv"));
  geometry.instanceCount = count;

  return geometry;
};

export type Box = {
  /** Top-left corner from the anchor (y down) and size, in world units. */
  x: number;
  y: number;
  w: number;
  h: number;
  color: THREE.Color;
  /** 0..1: when it lands, as a fraction of the landing. */
  delay: number;
};

export type Boxes = {
  mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.ShaderMaterial>;
  uniforms: {
    /** Landing progress 0..1. */
    uLand: { value: number };
    uAlpha: { value: number };
  };
  /** The point each box belongs to, in world coordinates. */
  anchors: THREE.InstancedBufferAttribute;
};

/** The boxes start as cells of the detector's head and drop onto their objects, staggered by `delay`. */
export const createBoxes = (boxes: readonly Box[]): Boxes => {
  const geometry = quadGeometry(boxes.length);
  const anchors = new THREE.InstancedBufferAttribute(new Float32Array(boxes.length * 3), 3);

  anchors.setUsage(THREE.DynamicDrawUsage);
  geometry.setAttribute("aAnchor", anchors);
  geometry.setAttribute("aRect", new THREE.InstancedBufferAttribute(new Float32Array(boxes.flatMap((b) => [b.x, b.y, b.w, b.h])), 4));
  geometry.setAttribute("aColor", new THREE.InstancedBufferAttribute(new Float32Array(boxes.flatMap((b) => b.color.toArray())), 3));
  geometry.setAttribute("aDelay", new THREE.InstancedBufferAttribute(new Float32Array(boxes.map((b) => b.delay)), 1));

  const uniforms = {
    uLine: { value: LINE },
    uBracket: { value: BRACKET },
    uFill: { value: FILL },
    uLand: { value: 0 },
    uAlpha: { value: 1 },
  };
  const material = new THREE.ShaderMaterial({
    uniforms,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    vertexShader: /* glsl */ `
      uniform float uLand, uAlpha;
      attribute vec3 aAnchor;
      attribute vec4 aRect;
      attribute vec3 aColor;
      attribute float aDelay;
      varying vec2 vUv;
      varying vec3 vColor;
      varying float vAlpha;
      void main() {
        float t = clamp((uLand - aDelay * ${LAND_DELAY_SPAN}) / ${LAND_DURATION}, 0.0, 1.0);
        float fallen = t * t * (3.0 - 2.0 * t);
        vec3 cell = vec3(aAnchor.x * ${HEAD_FLOOR.scale.toFixed(3)}, ${HEAD_FLOOR.height.toFixed(1)}, aAnchor.z * ${HEAD_FLOOR.scale.toFixed(3)});
        vec2 dims = mix(vec2(${CELL.toFixed(1)}), aRect.zw, fallen);
        vec2 centre = vec2(aRect.x + aRect.z * 0.5, -aRect.y - aRect.w * 0.5) * fallen;
        vec4 view = modelViewMatrix * vec4(mix(cell, aAnchor, fallen), 1.0);
        vUv = uv;
        vColor = aColor * ${GLOW};
        // A box off the map has no height.
        vAlpha = uAlpha * smoothstep(0.0, 0.12, t) * step(0.001, aRect.w);
        gl_Position = projectionMatrix * vec4(view.xy + centre + position.xy * dims, view.z, 1.0);
      }
    `,
    fragmentShader: BOX_FRAGMENT,
  });
  const mesh = new THREE.Mesh(geometry, material);

  mesh.frustumCulled = false;
  mesh.renderOrder = 3;

  return { mesh, uniforms, anchors };
};
