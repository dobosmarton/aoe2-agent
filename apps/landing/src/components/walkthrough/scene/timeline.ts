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
  /** `cursor`: 0 at the start, 1 to 3 on the hovered house spots; `build`: construction stage 0..5. */
  world: { dim: number; ghost: number; build: number; cursor: number };
  /** The captured frame. `on`: the village turns into it; `travel`: from the village to the detector. */
  slab: { on: number; travel: number };
  /** `pulse`: pulses run through the detector's plates, 0..5. */
  stack: { on: number; pulse: number };
  mind: { space: number };
  /**
   * The picked tile turns into the game. `on`: it moves to the middle and the rest of the
   * decision fades; `checked`: the actor found it still possible; `entered`: the camera is
   * in the village; `open`: the tile opens until the village fills the view.
   */
  action: { on: number; checked: number; entered: number; open: number };
  frame: { dim: number };
  boxes: { rise: number; alpha: number; labels: number };
  stamp: { on: number };
  /** `focus`: the light on the resource bar; `fields`: the outlines; `values`: reads the fields one by one. */
  hud: { focus: number; fields: number; values: number };
  flow: { t: number; on: number };
  sheets: { lift: number; seal: number };
  card: { on: number; travel: number };
  /** `on`: the dial; `filter`: rows ruled out, then the rest close ranks; `score`: the policy's bars and dial fill. */
  decide: { on: number; catalog: number; filter: number; score: number; pick: number };
  /** `keys`: key presses sent so far, 0..3; `dock`: the key strip slides from the open tile (0) to its place (1). */
  act: { keys: number; dock: number; cursor: number; click: number; placed: number; on: number };
  /** `status`: ledger rows reached, 0..3. */
  verify: { on: number; status: number };
};

export const createState = (hero: CameraPose): SceneState => ({
  cam: toCamState(hero),
  world: { dim: 0, ghost: 0, build: 0, cursor: 0 },
  slab: { on: 0, travel: 0 },
  stack: { on: 0, pulse: 0 },
  mind: { space: 0 },
  action: { on: 0, checked: 0, entered: 0, open: 0 },
  frame: { dim: 0 },
  boxes: { rise: 0, alpha: 0, labels: 0 },
  stamp: { on: 0 },
  hud: { focus: 0, fields: 0, values: 0 },
  flow: { t: 0, on: 0 },
  sheets: { lift: 0, seal: 0 },
  card: { on: 0, travel: 0 },
  decide: { on: 0, catalog: 0, filter: 0, score: 0, pick: 0 },
  act: { keys: 0, dock: 0, cursor: 0, click: 0, placed: 0, on: 0 },
  verify: { on: 0, status: 0 },
});

export const TIMELINE_LENGTH = 8;

export type Poses = Record<
  "hero" | "game" | "detect" | "hud" | "publish" | "decide" | "arrive" | "house" | "verify",
  CameraPose
>;

// Camera moves ease in and out; things that appear decelerate into place.
const MOVE = "power3.inOut";
// Moves that carry one chapter into the next: they start at once, with no pause before.
const GLIDE = "sine.inOut";
/** When the picked tile's inside changes to the village, and how long a cut takes. */
const ENTER_AT = 6.15;
const CUT = 0.001;
const ENTER = "expo.out";

type Tweens = {
  state: SceneState;
  /** Tweens `target` to `vars` from timeline time `at` for `duration`. */
  to: (target: object, at: number, duration: number, vars: gsap.TweenVars) => void;
  /** Moves the camera to a shot. */
  cam: (at: number, duration: number, pose: keyof Poses, ease?: string) => void;
};

// Capture: the camera rises into the game camera while the headline leaves. There the
// village and the captured frame are the same picture, so the one softly turns into the
// other, from the middle outwards, while the light around it goes.
const captureTweens = ({ state, to, cam }: Tweens): void => {
  cam(0.52, 0.66, "game", GLIDE);
  to(state.slab, 1.1, 0.62, { on: 1, ease: "none" });
  to(state.world, 1.3, 0.55, { dim: 1, ease: GLIDE });
  to(state.stamp, 1.48, 0.16, { on: 1 });
};

// Detect: the same frame glides out of the village to the station, and the camera goes
// with it in one move; the detector's plates unfold beside it and a pulse runs through
// them. Then the boxes land, outwards from the Town Center.
const detectTweens = ({ state, to, cam }: Tweens): void => {
  to(state.stamp, 1.86, 0.1, { on: 0 });
  cam(1.88, 0.41, "detect", GLIDE);
  to(state.slab, 1.88, 0.41, { travel: 1, ease: GLIDE });
  to(state.mind, 1.88, 0.34, { space: 1 });
  to(state.stack, 2.12, 0.24, { on: 1, ease: "power2.out" });
  to(state.stack, 2.28, 0.3, { pulse: 5, ease: "power1.inOut" });
  to(state.boxes, 2.5, 0.02, { alpha: 1 });
  to(state.boxes, 2.5, 0.28, { rise: 1, ease: "none" });
  to(state.boxes, 2.72, 0.1, { labels: 1, ease: ENTER });
};

// Read the HUD: closer to the same frame. The detector goes, the light narrows to the
// resource bar, and its fields are read one by one, left to right.
const readHudTweens = ({ state, to, cam }: Tweens): void => {
  to(state.stack, 3, 0.1, { on: 0 });
  to(state.boxes, 3, 0.15, { labels: 0, alpha: 0.12 });
  cam(3, 0.46, "hud", GLIDE);
  to(state.hud, 3.14, 0.32, { focus: 1, ease: GLIDE });
  to(state.hud, 3.4, 0.02, { fields: 1 });
  to(state.hud, 3.42, 0.36, { values: 1, ease: "none" });
};

// Publish: the boxes, the track IDs and the readings lift off as three sheets and
// seal into one Perception plate. The chapter ends as it seals, and Decide takes it on.
const publishTweens = ({ state, to, cam }: Tweens): void => {
  cam(4, 0.55, "publish", GLIDE);
  to(state.card, 4.1, 0.065, { on: 1 });
  to(state.boxes, 4.13, 0.325, { alpha: 0.6 });
  to(state.sheets, 4.13, 0.68, { lift: 1, ease: "none" });
  to(state.hud, 4.16, 0.325, { fields: 0, focus: 0 });
  to(state.flow, 4.16, 0.065, { on: 1 });
  to(state.flow, 4.195, 0.68, { t: 1, ease: "power1.inOut" });
  to(state.boxes, 4.455, 0.325, { alpha: 0.12 });
  to(state.frame, 4.5, 0.49, { dim: 0.55 });
  to(state.sheets, 4.68, 0.32, { seal: 1, ease: "none" });
  to(state.flow, 4.89, 0.1, { on: 0 });
  to(state.hud, 4.9, 0.08, { values: 0 });
};

// Decide, one step at a time: the plate glides to its dock and the camera
// arrives; the catalog lists; the plate's readings rule actions out and the rest close
// ranks; the policy scores them; it takes build_house. The frame goes once it is out of
// view.
const decideTweens = ({ state, to, cam }: Tweens): void => {
  cam(5, 0.26, "decide", GLIDE);
  to(state.card, 5, 0.26, { travel: 1, ease: GLIDE });
  to(state.decide, 5.2, 0.1, { on: 1, ease: ENTER });
  to(state.decide, 5.24, 0.14, { catalog: 1, ease: "none" });
  to(state.slab, 5.3, 0.02, { on: 0 });
  to(state.decide, 5.4, 0.24, { filter: 1, ease: "none" });
  to(state.decide, 5.67, 0.13, { score: 1, ease: "power2.out" });
  to(state.decide, 5.84, 0.08, { pick: 1, ease: MOVE });
};

// Act: the picked tile turns into the game. It moves to the middle as the rest of the
// decision fades, and the actor's check lands on it; then it opens like a window with the
// live village in it, until the village fills the view. Its key presses come out of it and
// slide down to the strip. The house hovers over three spots, its footprint red, red,
// green; the click; it is built.
const actTweens = ({ state, to, cam }: Tweens): void => {
  to(state.action, 6.02, 0.11, { on: 1 });
  to(state.card, 6.02, 0.1, { on: 0 });
  to(state.action, 6.115, 0.02, { checked: 1 });

  // The camera changes to the village while the canvas is out.
  cam(ENTER_AT, CUT, "arrive", "none");
  to(state.world, ENTER_AT, CUT, { dim: 0 });
  to(state.mind, ENTER_AT, CUT, { space: 0 });
  to(state.decide, ENTER_AT, CUT, { on: 0 });
  to(state.action, ENTER_AT, CUT, { entered: 1 });

  to(state.action, 6.165, 0.27, { open: 1, ease: GLIDE });
  cam(6.165, 0.3, "house", "sine.out");
  to(state.act, 6.27, 0.04, { on: 1 });
  to(state.act, 6.33, 0.09, { dock: 1 });
  to(state.act, 6.43, 0.073, { keys: 2, ease: "steps(2)" });
  to(state.world, 6.51, 0.036, { ghost: 1 });
  to(state.world, 6.51, 0.073, { cursor: 1, ease: "power2.out" });
  to(state.world, 6.62, 0.073, { cursor: 2, ease: "power2.inOut" });
  to(state.world, 6.73, 0.073, { cursor: 3, ease: "power2.inOut" });
  to(state.act, 6.815, 0.073, { click: 1, ease: "power2.out" });
  to(state.act, 6.815, 0.018, { placed: 1 });
  to(state.world, 6.82, 0.036, { ghost: 0 });
  to(state.world, 6.827, 0.146, { build: 5, ease: "none" });
  to(state.act, 6.91, 0.05, { keys: 3, ease: "none" });
};

// Verify: the ledger settles beside the new house, one line at a time; then back
// to the hero shot.
const verifyTweens = ({ state, to, cam }: Tweens): void => {
  cam(7, 0.3, "verify", GLIDE);
  to(state.verify, 7.05, 0.12, { on: 1, ease: ENTER });
  to(state.verify, 7.15, 0.05, { status: 1, ease: "none" });
  to(state.verify, 7.3, 0.12, { status: 2, ease: "none" });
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
