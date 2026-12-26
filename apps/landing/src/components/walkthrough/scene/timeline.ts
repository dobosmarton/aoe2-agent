import { gsap } from "gsap";

import type { CameraPose } from "./rig";

// Every animated value of the scene lives in one object. A paused GSAP timeline tweens
// it, and the scroll position seeks the timeline: time t means "chapter floor(t),
// fraction t % 1 of the way through it". Chapter 0 is the hero, 1 to 8 are the
// walkthrough chapters, so the timeline is 8 units long. Each chapter enters, plays
// its action and then holds for the last stretch, so a reader can look before the next
// one starts.

/**
 * The camera pose as the shots tween it. `zoom` is the natural log of the pose's size:
 * tweened that way a zoom runs at an even rate on screen (halving the view takes as
 * long at any size). Tweening the size itself makes a zoom out lurch at its start and a
 * zoom in rush at its end.
 */
export type CamState = Omit<CameraPose, "size"> & { zoom: number };

const toCamState = ({ size, ...rest }: CameraPose): CamState => ({ ...rest, zoom: Math.log(size) });

/** Writes the tweened camera into `out` as a pose. */
export const readCam = (cam: CamState, out: CameraPose): void => {
  out.tx = cam.tx;
  out.ty = cam.ty;
  out.tz = cam.tz;
  out.az = cam.az;
  out.el = cam.el;
  out.fov = cam.fov;
  out.size = Math.exp(cam.zoom);
};

export type SceneState = {
  /** The camera pose the shots tween. */
  cam: CamState;
  /**
   * `cursor`: 0 at the start, 1 to 3 on the hovered house spots; `walk`: the builder's way
   * to the site, 0..1; `build`: the house's construction, 0 to HOUSE_BUILT (world.ts).
   */
  world: { dim: number; ghost: number; walk: number; build: number; cursor: number };
  /** 1 while the agent reads the village: the detector, the boxes and the resource bar are on it. */
  reading: { on: number };
  /**
   * The detector. `window`: the outline of the captured window; `unfold`: its floors rise
   * from the village; `pulse`: runs up through them, 0..5; `glass`: the floors over the village.
   */
  stack: { window: number; unfold: number; pulse: number; glass: number; alpha: number };
  /** The actor takes the decision. `checked`: it found the action still possible; `entered`: it is at work in the village. */
  action: { checked: number; entered: number };
  /** `rise`: the boxes drop onto the village; `count`: their number shows. */
  boxes: { rise: number; alpha: number; labels: number; count: number };
  stamp: { on: number };
  /** `focus`: the resource bar shows; `fields`: the outlines; `values`: reads the fields one by one. */
  hud: { focus: number; fields: number; values: number };
  flow: { t: number; on: number };
  sheets: { lift: number; seal: number };
  card: { on: number; travel: number };
  /**
   * `on`: the policy's ideas in the village; `gather`: they rise from the plate; `catalog`:
   * their names; `filter`: the readings rule actions out; `score`: the probability gathers
   * in the rest; `pick`: one is certain.
   */
  decide: { on: number; gather: number; catalog: number; filter: number; score: number; pick: number };
  /** `keys`: key presses sent so far, 0..3 */
  act: { keys: number; cursor: number; click: number; placed: number; on: number };
  /** `status`: ledger rows reached, 0..3. */
  verify: { on: number; status: number };
};

export const createState = (hero: CameraPose): SceneState => ({
  cam: toCamState(hero),
  world: { dim: 0, ghost: 0, walk: 0, build: 0, cursor: 0 },
  reading: { on: 0 },
  stack: { window: 0, unfold: 0, pulse: 0, glass: 1, alpha: 1 },
  action: { checked: 0, entered: 0 },
  boxes: { rise: 0, alpha: 0, labels: 0, count: 0 },
  stamp: { on: 0 },
  hud: { focus: 0, fields: 0, values: 0 },
  flow: { t: 0, on: 0 },
  sheets: { lift: 0, seal: 0 },
  card: { on: 0, travel: 0 },
  decide: { on: 0, gather: 0, catalog: 0, filter: 0, score: 0, pick: 0 },
  act: { keys: 0, cursor: 0, click: 0, placed: 0, on: 0 },
  verify: { on: 0, status: 0 },
});

export const TIMELINE_LENGTH = 8;

export type Poses = Record<
  "hero" | "game" | "detect" | "hud" | "publish" | "decide" | "house" | "verify",
  CameraPose
>;

// Camera moves ease in and out; things that appear decelerate into place.
const MOVE = "power3.inOut";
// Moves that carry one chapter into the next: they start at once, with no pause before.
const GLIDE = "sine.inOut";
const ENTER = "expo.out";

type Tweens = {
  state: SceneState;
  /** Tweens `target` to `vars` from timeline time `at` for `duration`. */
  to: (target: object, at: number, duration: number, vars: gsap.TweenVars) => void;
  /** Moves the camera to a shot. */
  cam: (at: number, duration: number, pose: keyof Poses, ease?: string) => void;
};

// Capture: the camera rises into the game camera while the headline leaves. There the
// village is the picture the agent grabs: only the window's outline comes up around it.
const captureTweens = ({ state, to, cam }: Tweens): void => {
  cam(0.52, 0.66, "game", GLIDE);
  to(state.reading, 1.15, 0.02, { on: 1 });
  to(state.stack, 1.18, 0.24, { window: 1, ease: GLIDE });
  to(state.stamp, 1.3, 0.16, { on: 1 });
};

// Detect: the flat picture turns out to be a place. The camera moves round to its side and
// the detector's floors rise from the village, which is the network's input. A pulse runs
// up through them, the head lights, and its cells drop onto the village as boxes while the
// camera returns to the game's own angle and the floors fade.
const detectTweens = ({ state, to, cam }: Tweens): void => {
  to(state.stamp, 1.76, 0.08, { on: 0 });
  cam(1.8, 0.38, "detect", GLIDE);
  to(state.stack, 1.92, 0.36, { unfold: 1, ease: "none" });
  to(state.stack, 2.22, 0.24, { pulse: 5, ease: "power1.inOut" });
  to(state.boxes, 2.48, 0.02, { alpha: 1 });
  to(state.boxes, 2.48, 0.34, { rise: 1, ease: "none" });
  to(state.stack, 2.51, 0.13, { glass: 0, ease: GLIDE });
  cam(2.53, 0.3, "game", GLIDE);
  to(state.boxes, 2.74, 0.08, { count: 1 });
  to(state.boxes, 2.8, 0.08, { labels: 1, ease: ENTER });
};

// Read the HUD: closer to the same village. The detector goes, the village darkens behind
// the game's resource bar, and the bar's fields are read one by one, left to right.
const readHudTweens = ({ state, to, cam }: Tweens): void => {
  to(state.stack, 3, 0.12, { alpha: 0 });
  to(state.boxes, 3, 0.15, { labels: 0, count: 0, alpha: 0.12 });
  cam(3, 0.46, "hud", GLIDE);
  to(state.hud, 3.1, 0.24, { focus: 1, ease: GLIDE });
  to(state.world, 3.14, 0.32, { dim: 0.7, ease: GLIDE });
  to(state.hud, 3.4, 0.02, { fields: 1 });
  to(state.hud, 3.42, 0.36, { values: 1, ease: "none" });
};

// Publish: the boxes, the track IDs and the readings lift off as three sheets and
// seal into one Perception plate. The chapter ends as it seals, and Decide takes it on.
const publishTweens = ({ state, to, cam }: Tweens): void => {
  cam(4, 0.55, "publish", GLIDE);
  to(state.world, 4.02, 0.3, { dim: 0.35, ease: GLIDE });
  to(state.card, 4.1, 0.065, { on: 1 });
  to(state.boxes, 4.13, 0.325, { alpha: 0.6 });
  to(state.sheets, 4.13, 0.68, { lift: 1, ease: "none" });
  to(state.hud, 4.16, 0.325, { fields: 0, focus: 0 });
  to(state.flow, 4.16, 0.065, { on: 1 });
  to(state.flow, 4.195, 0.68, { t: 1, ease: "power1.inOut" });
  to(state.boxes, 4.455, 0.325, { alpha: 0.12 });
  to(state.world, 4.5, 0.49, { dim: 0.75, ease: GLIDE });
  to(state.sheets, 4.68, 0.32, { seal: 1, ease: "none" });
  to(state.flow, 4.89, 0.1, { on: 0 });
  to(state.hud, 4.9, 0.08, { values: 0 });
};

// Decide, one step at a time: the camera moves in on the village and the plate glides to
// its side; the policy's ideas rise from it and take shape where they would happen; the
// plate's readings break some of them; the points of the rest gather in the likeliest, and
// it is build_house.
const decideTweens = ({ state, to, cam }: Tweens): void => {
  cam(5, 0.26, "decide", GLIDE);
  to(state.card, 5, 0.26, { travel: 1, ease: GLIDE });
  to(state.world, 5, 0.26, { dim: 0.62, ease: GLIDE });
  to(state.boxes, 5, 0.12, { alpha: 0 });
  to(state.reading, 5.14, 0.02, { on: 0 });
  to(state.decide, 5.14, 0.04, { on: 1 });
  to(state.decide, 5.16, 0.26, { gather: 1, ease: "none" });
  to(state.decide, 5.3, 0.16, { catalog: 1, ease: "none" });
  to(state.decide, 5.46, 0.2, { filter: 1, ease: "none" });
  to(state.decide, 5.66, 0.22, { score: 1, ease: "none" });
  to(state.decide, 5.86, 0.08, { pick: 1, ease: MOVE });
};

// Act: the actor's check lands on the picked action, the village gets its light back and
// the camera moves in. The imagined house is now the one on the cursor. It hovers over
// three spots, its footprint red, red, green; the click puts the site down, and the
// builder walks to it and starts work.
const actTweens = ({ state, to, cam }: Tweens): void => {
  to(state.action, 6.05, 0.02, { checked: 1 });
  to(state.card, 6.08, 0.1, { on: 0 });
  cam(6.1, 0.32, "house", GLIDE);
  to(state.world, 6.1, 0.3, { dim: 0, ease: GLIDE });
  to(state.action, 6.2, 0.02, { entered: 1 });
  to(state.act, 6.36, 0.05, { on: 1 });
  to(state.act, 6.43, 0.073, { keys: 2, ease: "steps(2)" });
  to(state.decide, 6.5, 0.04, { on: 0 });
  to(state.world, 6.5, 0.036, { ghost: 1 });
  to(state.world, 6.53, 0.073, { cursor: 1, ease: "power2.out" });
  to(state.world, 6.63, 0.073, { cursor: 2, ease: "power2.inOut" });
  to(state.world, 6.735, 0.073, { cursor: 3, ease: "power2.inOut" });
  to(state.act, 6.815, 0.073, { click: 1, ease: "power2.out" });
  to(state.act, 6.815, 0.018, { placed: 1 });
  to(state.world, 6.82, 0.036, { ghost: 0 });
  to(state.world, 6.84, 0.11, { walk: 1, ease: "none" });
  to(state.world, 6.95, 0.5, { build: 3, ease: "none" });
  to(state.act, 6.91, 0.05, { keys: 3, ease: "none" });
};

// Verify: the ledger settles beside the site, one line at a time, as the house goes up;
// it confirms the order once the house stands. Then back to the hero shot.
const verifyTweens = ({ state, to, cam }: Tweens): void => {
  cam(7, 0.3, "verify", GLIDE);
  to(state.verify, 7.05, 0.12, { on: 1, ease: ENTER });
  to(state.verify, 7.15, 0.05, { status: 1, ease: "none" });
  to(state.verify, 7.3, 0.12, { status: 2, ease: "none" });
  // The population cap rises when the house stands.
  to(state.world, 7.46, 0.04, { build: 4, ease: "none" });
  to(state.verify, 7.5, 0.12, { status: 3, ease: "none" });
  to(state.act, 7.72, 0.1, { on: 0, keys: 0 });
  to(state.verify, 7.74, 0.1, { on: 0 });
  cam(7.76, 0.24, "hero", GLIDE);
};

export const buildTimeline = (state: SceneState, poses: Poses): gsap.core.Timeline => {
  const timeline = gsap.timeline({ paused: true, defaults: { ease: "power2.inOut" } });

  const to: Tweens["to"] = (target, at, duration, vars) => {
    timeline.to(target, { ...vars, duration }, at);
  };

  const cam: Tweens["cam"] = (at, duration, pose, ease = MOVE) => to(state.cam, at, duration, { ...toCamState(poses[pose]), ease });
  const tweens = { state, to, cam };

  captureTweens(tweens);
  detectTweens(tweens);
  readHudTweens(tweens);
  publishTweens(tweens);
  decideTweens(tweens);
  actTweens(tweens);
  verifyTweens(tweens);
  timeline.set({}, {}, TIMELINE_LENGTH);

  return timeline;
};
