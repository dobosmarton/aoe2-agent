// GLSL shared by the scene's custom materials.

/** Passes the plane's uv to the fragment shader as `vUv`. */
export const GLSL_UV_VERTEX = /* glsl */ `
  varying vec2 vUv;
  void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }
`;

/** Ends a fragment shader the way three's built-in materials do: tone mapping, then the output colour space. */
export const GLSL_OUTPUT_COLOR = /* glsl */ `
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
`;

/** The size in device px of a point `tiles` wide. `halfPixels`: half the view's height in device px. */
export const GLSL_POINT_SIZE = /* glsl */ `
  float pointSize(float tiles, float w, float halfPixels) { return max(1.5, tiles * projectionMatrix[1][1] * halfPixels / w); }
`;
