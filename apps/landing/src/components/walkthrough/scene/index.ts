import * as THREE from "three";

import turn from "../turn-data.json";
import { BOARD_W, type Board, createBoard } from "./board";
import { createCanvas } from "./card";
import { createDecide, type Decide } from "./decide";
import { createDetections, type Detections } from "./detections";
import { createFeed, type Feed } from "./feed";
import { createFlow, type Flow } from "./flow";
import { HERO_FADE_END, HERO_FADE_START, type SafeArea, subjectFit } from "./framing";
import { buildLayout, type GroundPoint, type Layout } from "./layout";
import { createLabels, type Labels } from "./labels";
import { setLineResolution } from "./lines";
import { createMind, MIND, type Mind, type VillagePlane } from "./mind";
import { createStack, type Stack } from "./stack";
import { createOverlays } from "./overlays";
import { createPost, type Post } from "./post";
import { PLATE_H, PLATE_W } from "./publish";
import { applyPose, type CameraPose } from "./rig";
import { createSelection } from "./select";
import type { SpriteMeta } from "./sprites";
import { buildTimeline, createState, readCam, TIMELINE_LENGTH, type Poses, type SceneState } from "./timeline";
import type { TurnData } from "./types";
import type { VillagerCheck } from "./villagers";
import { createWorld, HOUSE_BUILT, type World, type WorldTextures } from "./world";

export type SceneHandle = {
  /** Scroll position in timeline units: chapter index plus the fraction read. */
  setProgress: (progress: number) => void;
  /**
   * Where to frame each shot's subject, and the hero's (defaults to the same).
   * `stacked`: the caption sits under the scene (phones and tablets held upright).
   */
  setSafe: (area: SafeArea, layout?: { hero?: SafeArea; stacked?: boolean }) => void;
  /** Resolves when the scene has drawn its warm-up frames and can replace the poster. */
  shown: Promise<void>;
  dispose: () => void;
};

type MountOptions = {
  /** Holds the WebGL canvas and the label layer; sized by CSS. */
  view: HTMLElement;
  /** Receives `--wt-*` custom properties and state attributes for 2D overlays. */
  stage: HTMLElement;
  /** Base URL of public/walkthrough. */
  assets: string;
  /** Where the reader already is (timeline units); a reload mid-page starts there. */
  progress: number;
};

type DebugInfo = {
  frames: number;
  narrow: boolean;
  dpr: number;
  calls: number;
  triangles: number;
  gameSize: number;
  poses: Poses;
  villagers: VillagerCheck;
};

type DebugHooks = {
  setPose: (pose: Partial<CameraPose> | null) => void;
  setCentred: (on: boolean) => void;
  info: () => DebugInfo;
  /** Every selectable object with the screen position (CSS px) of its middle. */
  selectables: () => { kind: string; x: number; y: number }[];
  /** Mean ms per frame over `frames` frames drawn back to back, GPU included. */
  bench: (frames: number) => number;
};

/** Hooks for the stills script and the browser console. */
export type DebugStage = HTMLElement & { wtProgress?: number; wtDebug?: DebugHooks };

// The game camera: 45 degrees round, 30 degrees up, so tiles draw as 2:1 diamonds.
const GAME_AZ = 45;
const GAME_EL = 30;
const GAME_FOV = 8;
// Flatter still, where the window's outline lies on the ground: its far edge is as long as the near one.
const FLAT_FOV = 3;
// Distance from the village centre to the mind, along the game camera's axis.
const MIND_DISTANCE = 45;
// Most pixels a frame renders (device pixels), about 2x of a 1440 x 900 window.
const PIXEL_BUDGET = 5.2e6;
// Pixel ratio phones always use, and that other screens fall back to when frames run long.
const REDUCED_DPR = 1.5;
// Frames longer than this (seconds), back to back, mean the GPU cannot keep up at 2x.
const SLOW_FRAME = 0.026;
const SLOW_FRAMES_BEFORE_FALLBACK = 60;
// Frame pacing (see createFrameLoop).
// Shortest gap (ms) between two active frames: every refresh of a display up to 165 Hz,
// every second one of a 240 Hz display.
const ACTIVE_MIN_GAP = 5.5;
const IDLE_INTERVAL = 1000 / 30;
// An idle frame may come this much (ms) early: refreshes do not land on exact multiples.
const IDLE_SLACK = 4;
const REST_AFTER = 60_000;
const POINTER_ACTIVE = 1500;
// Scroll positions closer than this to the target count as settled.
const SETTLED = 0.0005;
// The first frames compile shaders and upload textures, and one of them can take some
// hundred ms. The scene stays under the poster for these frames, and scene time starts
// after them.
const WARM_UP_FRAMES = 2;
// Milliseconds the page takes to fade the scene in over the poster. The scene gives it
// to globals.css as `--wt-reveal`, so the fade and the camera hold below stay in step.
const REVEAL_FADE_MS = 600;
// Seconds the camera holds the hero shot from the first frame: the fade, with a margin.
// The poster is a still of that shot with no pointer lean, so the camera holds it until
// the poster is gone.
const REVEAL = REVEAL_FADE_MS / 1000 + 0.2;
// The hero drifts and follows the pointer up to chapter 1, and again from here on, as
// the last chapter hands back to the hero shot.
const HERO_RETURN = 7.8;
// The stacked layout frames the narrow shots, and so does a safe area narrower than
// this many CSS px (phones on their side).
const NARROW_WIDTH = 544;
const SMALL_SCREEN = "(max-width: 767px)";
const INPUTS = ["keydown", "wheel", "touchstart", "pointerdown"] as const;
const BACKDROP_SIZE = { w: 512, h: 288 };

type Art = { meta: SpriteMeta; world: WorldTextures; hud: THREE.Texture };

/** The game camera's view and its axes. */
type GameView = {
  /** Half-height of the recorded frame on the ground plane's screen, in world units. */
  size: number;
  /** The recorded frame's width over its height. */
  aspect: number;
  /** Towards the camera, and the screen's right and up. */
  axis: THREE.Vector3;
  right: THREE.Vector3;
  up: THREE.Vector3;
};

type ViewSize = {
  /** CSS px. */
  width: number;
  height: number;
  /** Half the view's height in device px. */
  halfPixels: number;
};

type Pointer = {
  /** Pointer position, -1..1 over the window, and its smoothed follower. */
  x: number;
  y: number;
  sx: number;
  sy: number;
  /** When a mouse last moved (ms); a touch is a scroll and does not lean the camera. */
  lastMouse: number;
};

type Render = (delta: number, active: boolean) => void;

// The space around the map and the mind: deep blue-black with a soft glow behind the
// subject, darker towards the corners. Grain in post (post.ts) keeps it from banding.
const createBackdrop = (): THREE.Texture => {
  const { w, h } = BACKDROP_SIZE;
  const [canvas, g] = createCanvas(w, h);

  g.fillStyle = "#00030b";
  g.fillRect(0, 0, w, h);

  const glow = g.createRadialGradient(300, 120, 10, 300, 130, 320);

  glow.addColorStop(0, "rgba(0, 56, 135, 0.55)");
  glow.addColorStop(0.45, "rgba(0, 23, 89, 0.32)");
  glow.addColorStop(1, "rgba(0, 3, 11, 0)");
  g.fillStyle = glow;
  g.fillRect(0, 0, w, h);

  const low = g.createRadialGradient(90, 300, 10, 90, 300, 260);

  low.addColorStop(0, "rgba(29, 0, 137, 0.16)");
  low.addColorStop(1, "rgba(0, 3, 11, 0)");
  g.fillStyle = low;
  g.fillRect(0, 0, w, h);

  const texture = new THREE.CanvasTexture(canvas);

  texture.colorSpace = THREE.SRGBColorSpace;

  return texture;
};

const loadTexture = (url: string): Promise<THREE.Texture> =>
  new Promise((resolve, reject) => new THREE.TextureLoader().load(url, resolve, undefined, reject));

const isSpriteMeta = (value: unknown): value is SpriteMeta =>
  typeof value === "object" && value !== null && "size" in value && "sprites" in value;

const loadSpriteMeta = async (url: string): Promise<SpriteMeta> => {
  const response = await fetch(url);

  if (!response.ok) {
    throw new Error(`${url}: ${response.status}`);
  }

  const meta: unknown = await response.json();

  if (!isSpriteMeta(meta)) {
    throw new Error(`${url}: not a sprite sheet description`);
  }

  return meta;
};

const loadArt = async (assets: string, small: boolean): Promise<Art> => {
  const art = `${assets}/aoe2`;
  const [meta, atlas, grass, patchy, dirt, forest, farm, ploughed, visibility, hud] = await Promise.all([
    loadSpriteMeta(`${art}/sprites.json`),
    // The half-size atlas: the sprite rects are divided by the manifest's size, not the image's.
    loadTexture(`${art}/sprites${small ? "-1024" : ""}.webp`),
    loadTexture(`${art}/grass.webp`),
    loadTexture(`${art}/grass_patchy.webp`),
    loadTexture(`${art}/dirt.webp`),
    loadTexture(`${art}/forest.webp`),
    loadTexture(`${art}/farm.webp`),
    loadTexture(`${art}/farm_ploughed.webp`),
    loadTexture(`${art}/visibility.png`),
    loadTexture(`${assets}/hud.webp`),
  ]);

  return { meta, world: { atlas, grass, patchy, dirt, forest, farm, ploughed, visibility }, hud };
};

/** The renderer, with the resource bar's texture set up for it. */
const createRenderer = (hud: THREE.Texture): THREE.WebGLRenderer => {
  // The default power preference lets dual-GPU laptops stay on the integrated GPU.
  const renderer = new THREE.WebGLRenderer({ antialias: false, stencil: false, depth: false });

  renderer.outputColorSpace = THREE.SRGBColorSpace;
  // Count draw calls over the whole frame (shadow, scene and post passes), not per pass.
  renderer.info.autoReset = false;

  hud.colorSpace = THREE.SRGBColorSpace;
  hud.anisotropy = renderer.capabilities.getMaxAnisotropy();

  renderer.domElement.className = "wt-canvas";

  return renderer;
};

// The world is drawn unlit, as the game draws it: sprites carry their own shading
// and shadows. The lights only shape the mind's few lit materials.
const addLights = (scene: THREE.Scene): void => {
  const rim = new THREE.DirectionalLight("#8fb4ff", 1.2);

  rim.position.set(-20, 30, 20);
  scene.add(new THREE.HemisphereLight("#e2eeff", "#1a2030", 1.2), rim);
};

const createGameView = (frame: TurnData["frame"], tileWidth: number): GameView => {
  const aspect = frame.width / frame.height;
  const size = frame.height / 2 / (tileWidth / Math.SQRT2);
  const az = THREE.MathUtils.degToRad(GAME_AZ);
  const el = THREE.MathUtils.degToRad(GAME_EL);
  const axis = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.sin(el), Math.cos(el) * Math.sin(az));
  const right = new THREE.Vector3(Math.SQRT1_2, 0, -Math.SQRT1_2);
  const up = new THREE.Vector3().crossVectors(axis, right);

  return { size, aspect, axis, right, up };
};

/** A camera that sees exactly the game window. */
const createWindowCamera = ({ size, aspect }: GameView): THREE.PerspectiveCamera => {
  const camera = new THREE.PerspectiveCamera();

  applyPose(camera, { tx: 0, ty: 0, tz: 0, az: GAME_AZ, el: GAME_EL, size, fov: GAME_FOV }, aspect, 1);

  return camera;
};

// The mind sits on the game camera's axis, turned to it. Its scale makes the window fill
// that camera's view there.
const createMindRoot = ({ size, aspect, axis, right, up }: GameView): { root: THREE.Group; village: VillagePlane } => {
  const frameHalf = BOARD_W / aspect / 2;
  const scale = (size - MIND_DISTANCE * Math.tan(THREE.MathUtils.degToRad(GAME_FOV / 2))) / frameHalf;
  const root = new THREE.Group();

  root.position.copy(axis).multiplyScalar(MIND_DISTANCE);
  root.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(right, up, axis));
  root.scale.setScalar(scale);

  return { root, village: { z: -MIND_DISTANCE / scale, scale: size / frameHalf / scale } };
};

type SceneParts = {
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  layout: Layout;
  world: World;
  game: GameView;
  /** Holds everything of the mind, in its local frame. */
  mindRoot: THREE.Group;
  board: Board;
  /** The village as the agent captures it. */
  feed: Feed;
  detections: Detections;
  stack: Stack;
  mind: Mind;
  flow: Flow;
  /** The policy and its actions over the village. */
  decide: Decide;
};

/** The village and, on the viewer's side of it, the mind. */
const assembleScene = (renderer: THREE.WebGLRenderer, data: TurnData, art: Art, labels: Labels, mono: string, small: boolean): SceneParts => {
  const scene = new THREE.Scene();

  scene.background = createBackdrop();

  const camera = new THREE.PerspectiveCamera(30, 1, 0.1, 500);

  const layout = buildLayout(data);
  const world = createWorld(layout, art.world, art.meta);

  scene.add(world.group);
  addLights(scene);

  const game = createGameView(data.frame, layout.tw);
  const { root: mindRoot, village } = createMindRoot(game);

  scene.add(mindRoot);

  const board = createBoard(data, art.hud);
  const detections = createDetections(data, layout, world.workers, game);
  const hidden = [mindRoot, detections.mesh];
  const feed = createFeed({ renderer, scene, camera: createWindowCamera(game), hidden });
  // The camera looks down at 30 degrees, so the window covers twice its height on the ground.
  const stack = createStack(feed.texture, labels, { width: 2 * game.size * game.aspect, depth: 4 * game.size });

  hidden.push(stack.group);
  detections.mesh.visible = false;
  scene.add(detections.mesh, stack.group);

  const mind = createMind(data, board, mono, village);

  mindRoot.add(mind.group);

  const flow = createFlow(data, board, MIND.plate);

  board.group.add(flow.object);

  const decide = createDecide({ labels, layout, sprites: world.sprites, plate: mind.plate, plateSize: new THREE.Vector2(PLATE_W, PLATE_H), factAt: mind.factAt, small });

  scene.add(decide.points);

  mindRoot.updateMatrixWorld(true);

  return { scene, camera, layout, world, game, mindRoot, board, feed, detections, stack, mind, flow, decide };
};

/** Centre of a group of ground points, and how far the farthest one is from it. */
const spread = (points: readonly GroundPoint[]): { centre: GroundPoint; reach: number } => {
  const centre = points.reduce((c, p) => ({ x: c.x + p.x / points.length, z: c.z + p.z / points.length }), { x: 0, z: 0 });
  const reach = Math.max(...points.map((p) => Math.hypot(p.x - centre.x, p.z - centre.z)));

  return { centre, reach };
};

/** A shot at the station, straight on: `x`, `y` and `size` in window units. */
type StationPoser = (x: number, y: number, size: number) => CameraPose;

const createStationPoser =
  (station: THREE.Object3D): StationPoser =>
  (x, y, size) => {
    const t = station.localToWorld(new THREE.Vector3(x, y, 0));

    return { tx: t.x, ty: t.y, tz: t.z, az: GAME_AZ, el: GAME_EL, size: size * station.getWorldScale(new THREE.Vector3()).x, fov: GAME_FOV };
  };

type ShotSubjects = {
  layout: Layout;
  game: GameView;
  board: Board;
  atStation: StationPoser;
  /** The three house spots. */
  spots: { centre: GroundPoint; reach: number; green: GroundPoint };
};

const createWidePoses = ({ layout, game, board, atStation, spots }: ShotSubjects): Poses => {
  const { x: hudX, y: hudY } = board.hud.position;
  const house: CameraPose = { tx: spots.centre.x, ty: 0.6, tz: spots.centre.z, az: GAME_AZ, el: GAME_EL, size: Math.max(6, spots.reach * 1.3), fov: 26 };

  return {
    // World shots keep the game's own angle and only pan and zoom: the sprites are flat
    // pictures drawn for it, so the ground would turn under them.
    hero: { tx: layout.tc.x * 0.5 + 1.5, ty: 0, tz: layout.tc.z * 0.5 - 1.5, az: GAME_AZ, el: GAME_EL, size: 9.5, fov: 28 },
    // The whole game window, with its outline.
    game: { tx: 0, ty: 0, tz: 0, az: GAME_AZ, el: GAME_EL, size: game.size * 1.5, fov: FLAT_FOV },
    // From the side: the village as the ground floor of the detector. Every sprite turns
    // with the camera, and the boxes come when it is back at the game's angle.
    detect: { tx: 0, ty: 18.5, tz: 0, az: GAME_AZ - 26, el: 23, size: 31.5, fov: 10 },
    hud: atStation(hudX + 0.1, hudY - 0.7, 3.7),
    // The village and the plate the sheets seal into.
    publish: atStation(0.4, 2.2, 7.6),
    // The village from nearer, and the plate over it.
    decide: atStation(0, 0.75, 4.2),
    house,
    verify: { tx: spots.green.x, ty: 1, tz: spots.green.z, az: GAME_AZ, el: GAME_EL, size: 6.5, fov: 26 },
  };
};

// Narrow views (the stacked layout, phones on their side) fit a subject by its width:
// these shots are re-centred and widened so nothing runs off the sides.
const createNarrowPoses = (wide: Poses, board: Board, atStation: StationPoser): Poses => {
  const { x: hudX, y: hudY } = board.hud.position;

  return {
    ...wide,
    hud: atStation(hudX + 0.1, hudY - 0.7, 3.4),
  };
};

type Scrubber = {
  /** Sets the scroll position the scene settles towards (timeline units). */
  setTarget: (progress: number) => void;
  /** Damps the position towards the target and seeks the timeline there; returns the position. */
  advance: (delta: number) => number;
  /** True until the position has settled on the target. */
  isSettling: () => boolean;
  /** Rebuilds the timeline for other camera poses. */
  rebuild: (poses: Poses) => void;
  dispose: () => void;
};

const createScrubber = (state: SceneState, poses: Poses, initial: number): Scrubber => {
  let timeline = buildTimeline(state, poses);
  let target = initial;
  let current = -1;
  let seeked = -1;

  const advance = (delta: number): number => {
    // Lenis already smooths the wheel; this light damping only removes steps from
    // keyboard and scrollbar jumps. Frame-rate independent.
    current = current < 0 ? target : THREE.MathUtils.damp(current, target, 9, delta);

    if (Math.abs(target - current) < SETTLED) {
      current = target;
    }

    if (current !== seeked) {
      timeline.seek(Math.min(TIMELINE_LENGTH, Math.max(0, current)), false);
      seeked = current;
    }

    return current;
  };

  // GSAP records each tween's start when it first plays; rewind the old timeline to put
  // every value back where it started before the new one is built from them.
  const rebuild = (next: Poses): void => {
    timeline.seek(0, false);
    timeline.kill();
    timeline = buildTimeline(state, next);
    seeked = -1;
  };

  return {
    setTarget: (progress) => {
      target = progress;
    },
    advance,
    isSettling: () => current < 0 || Math.abs(target - current) > SETTLED,
    rebuild,
    dispose: () => {
      timeline.kill();
    },
  };
};

type Framing = {
  /** Points the camera at the safe area's centre for this view size (CSS px). */
  apply: (width: number, height: number) => void;
  setSafe: (area: SafeArea, hero: SafeArea) => void;
  /** 1 while the hero's own area frames the shot, 0 once the chapters' area does. */
  setHeroWeight: (weight: number) => void;
  /** Debug: frame on the whole view, ignoring the safe areas. */
  setCentred: (on: boolean) => void;
  /** How much the view widens so the subject box fits the safe area. */
  fit: () => number;
};

// Each shot's subject is framed in the safe area: the camera's principal point moves
// to the safe area's centre (a view offset), and `fit` scales the view so the subject
// box fits inside it. The hero frames its subject in its own area (above its text on
// phones) and hands over to the chapters' area as its text fades.
const createFraming = (camera: THREE.PerspectiveCamera): Framing => {
  let fit = 1;
  let safe: SafeArea | null = null;
  let heroSafe: SafeArea | null = null;
  let heroWeight = 1;
  let centred = false;
  let framed = "";

  const apply = (width: number, height: number): void => {
    const whole = { left: 0, top: 0, right: width, bottom: height };
    const a = !centred && safe ? safe : whole;
    const b = !centred && heroSafe ? heroSafe : a;
    const w = heroWeight;
    const s = {
      left: a.left + (b.left - a.left) * w,
      top: a.top + (b.top - a.top) * w,
      right: a.right + (b.right - a.right) * w,
      bottom: a.bottom + (b.bottom - a.bottom) * w,
    };
    const key = `${width} ${height} ${s.left.toFixed(1)} ${s.top.toFixed(1)} ${s.right.toFixed(1)} ${s.bottom.toFixed(1)}`;

    if (key === framed) {
      return;
    }

    framed = key;
    fit = subjectFit(height, s);
    camera.setViewOffset(width, height, width / 2 - (s.left + s.right) / 2, height / 2 - (s.top + s.bottom) / 2, width, height);
  };

  return {
    apply,
    setSafe: (area, hero) => {
      safe = area;
      heroSafe = hero;
    },
    setHeroWeight: (weight) => {
      heroWeight = weight;
    },
    setCentred: (on) => {
      centred = on;
    },
    fit: () => fit,
  };
};

type Viewport = {
  size: Readonly<ViewSize>;
  /** Sizes the renderer, the post chain and the framing to the view. */
  resize: () => void;
  /** Falls back to the reduced pixel ratio if back-to-back frames keep running long. */
  noteFrameTime: (delta: number) => void;
};

type ViewportParts = {
  view: HTMLElement;
  renderer: THREE.WebGLRenderer;
  post: Post;
  framing: Framing;
  small: boolean;
};

// Full sharpness on desktop; phones and slow machines render at 1.5x. Large windows
// render at most PIXEL_BUDGET pixels: a frame's cost follows its pixel count.
const createViewport = ({ view, renderer, post, framing, small }: ViewportParts): Viewport => {
  const size: ViewSize = { width: 1, height: 1, halfPixels: 1 };
  let maxDpr = small ? REDUCED_DPR : 2;
  let slowFrames = 0;

  const resize = (): void => {
    size.width = Math.max(1, view.clientWidth);
    size.height = Math.max(1, view.clientHeight);

    const { width, height } = size;
    const budget = Math.max(1, Math.sqrt(PIXEL_BUDGET / (width * height)));
    const dpr = Math.min(window.devicePixelRatio, maxDpr, budget);

    renderer.setPixelRatio(dpr);
    renderer.setSize(width, height, false);
    setLineResolution(width, height);
    post.setSize(width, height);
    framing.apply(width, height);
    size.halfPixels = (height * dpr) / 2;
  };

  // A 2x frame costs about 1.8x as much as a 1.5x one.
  const noteFrameTime = (delta: number): void => {
    if (maxDpr <= REDUCED_DPR) {
      return;
    }

    slowFrames = delta > SLOW_FRAME ? slowFrames + 1 : Math.max(0, slowFrames - 1);

    if (slowFrames > SLOW_FRAMES_BEFORE_FALLBACK) {
      maxDpr = REDUCED_DPR;
      resize();
    }
  };

  return { size, resize, noteFrameTime };
};

/** Tracks the pointer and wakes the loop on any input; returns the clean-up. */
const listenToInput = (pointer: Pointer, wake: () => void): (() => void) => {
  const onPointer = (event: PointerEvent): void => {
    // Only a mouse leans the camera; a touch is a scroll.
    if (event.pointerType === "mouse") {
      pointer.x = (event.clientX / window.innerWidth) * 2 - 1;
      pointer.y = (event.clientY / window.innerHeight) * 2 - 1;
      pointer.lastMouse = performance.now();
    }

    wake();
  };

  window.addEventListener("pointermove", onPointer, { passive: true });

  for (const type of INPUTS) {
    window.addEventListener(type, wake, { passive: true });
  }

  return () => {
    window.removeEventListener("pointermove", onPointer);

    for (const type of INPUTS) {
      window.removeEventListener(type, wake);
    }
  };
};

type FrameLoop = {
  start: () => void;
  /** Draws soon: input arrived or something changed. */
  wake: () => void;
  dispose: () => void;
};

// The scene draws only as often as it has to. At the display's own rate while something
// moves on purpose: the scroll position settling, the mouse leaning the camera, the
// scene's reveal on load. A fixed 60 fps there would draw 45 fps on a 90 Hz display,
// and half the refreshes of a 120 Hz one under captions that scroll at the full rate.
// 30 fps while it only idles (villagers, clouds, drift), woken by a timer rather than
// every display refresh. Nothing after a minute without input, off screen or in a
// hidden tab; any input wakes it. Scene time only advances while it draws, so the
// villagers carry on where they stopped.
const createFrameLoop = (stage: HTMLElement, isActive: (now: number) => boolean, render: Render): FrameLoop => {
  let running = false;
  let visible = true;
  let rafId = 0;
  let timeoutId = 0;
  let lastFrame = -1;
  let lastInput = performance.now();

  // `frame` and `schedule` call each other; `frame` only runs once `schedule` exists.
  const frame = (now: number): void => {
    rafId = 0;

    if (!running) {
      return;
    }

    const active = isActive(now);

    if (lastFrame < 0 || now - lastFrame >= (active ? ACTIVE_MIN_GAP : IDLE_INTERVAL - IDLE_SLACK)) {
      const delta = lastFrame < 0 ? 1 / 60 : Math.min(0.1, (now - lastFrame) / 1000);

      lastFrame = now;
      render(delta, active);
    }

    schedule();
  };

  const schedule = (): void => {
    if (!running || rafId || timeoutId) {
      return;
    }

    const now = performance.now();

    if (isActive(now)) {
      rafId = requestAnimationFrame(frame);

      return;
    }

    // At rest: wait for input (wake).
    if (now - lastInput > REST_AFTER) {
      return;
    }

    timeoutId = window.setTimeout(
      () => {
        timeoutId = 0;

        if (running) {
          rafId = requestAnimationFrame(frame);
        }
      },
      Math.max(0, lastFrame + IDLE_INTERVAL - now - 6),
    );
  };

  const wake = (): void => {
    lastInput = performance.now();

    // Active input should not wait for an idle timer.
    if (timeoutId && isActive(lastInput)) {
      clearTimeout(timeoutId);
      timeoutId = 0;
    }

    schedule();
  };

  const start = (): void => {
    if (running || !visible || document.hidden) {
      return;
    }

    running = true;
    lastFrame = -1;
    lastInput = performance.now();
    schedule();
  };

  const stop = (): void => {
    running = false;
    cancelAnimationFrame(rafId);
    clearTimeout(timeoutId);
    rafId = timeoutId = 0;
  };

  // Entries queue in order: the last one is the stage's current state.
  const intersection = new IntersectionObserver((entries) => {
    const entry: IntersectionObserverEntry | undefined = entries.at(-1);

    visible = entry?.isIntersecting ?? true;

    if (visible) {
      start();
    } else {
      stop();
    }
  });

  intersection.observe(stage);

  const onVisibility = (): void => {
    if (document.hidden) {
      stop();
    } else {
      start();
    }
  };

  document.addEventListener("visibilitychange", onVisibility);

  const dispose = (): void => {
    stop();
    intersection.disconnect();
    document.removeEventListener("visibilitychange", onVisibility);
  };

  return { start, wake, dispose };
};

type CameraDirector = {
  /** The pose the camera took this frame. */
  pose: Readonly<CameraPose>;
  /** Places the camera for this frame: the timeline's shot with its drift and pointer lean, or the debug pose. */
  place: (time: number, delta: number, progress: number) => void;
  setDebugPose: (pose: Partial<CameraPose> | null) => void;
  hasDebugPose: () => boolean;
};

type DirectorParts = {
  camera: THREE.PerspectiveCamera;
  state: SceneState;
  pointer: Pointer;
  framing: Framing;
  size: Readonly<ViewSize>;
  small: boolean;
  start: CameraPose;
};

const createCameraDirector = ({ camera, state, pointer, framing, size, small, start }: DirectorParts): CameraDirector => {
  const pose: CameraPose = { ...start };
  let debugPose: Partial<CameraPose> | null = null;

  // The hero drifts and follows the pointer; every other shot breathes a little and
  // leans towards the pointer, so a held beat is never frozen.
  const animate = (time: number, hero: number): void => {
    pose.az += hero * (Math.sin(time * 0.08) * 3 + pointer.sx * 3);
    pose.el += hero * pointer.sy * 1.5;

    const held = 1 - hero;

    pose.az += held * (Math.sin(time * 0.13) * 0.7 + pointer.sx * (small ? 0 : 1.1));
    pose.el += held * (Math.sin(time * 0.1 + 1.3) * 0.35 + pointer.sy * (small ? 0 : 0.5));
    pose.size *= 1 + hero * Math.sin(time * 0.11) * 0.03;
  };

  const place = (time: number, delta: number, progress: number): void => {
    // The hero's drift and pointer lean fade out by chapter 1.
    const hero = THREE.MathUtils.clamp(1 - progress, 0, 1) + THREE.MathUtils.clamp(progress - HERO_RETURN, 0, 1);

    // The lean starts from none once the poster is gone.
    const lean = time < REVEAL ? 0 : 3;

    pointer.sx = THREE.MathUtils.damp(pointer.sx, pointer.x, lean, delta);
    pointer.sy = THREE.MathUtils.damp(pointer.sy, pointer.y, lean, delta);

    readCam(state.cam, pose);
    Object.assign(pose, debugPose ?? {});

    if (!debugPose) {
      animate(time, hero);
    }

    applyPose(camera, pose, size.width / size.height, framing.fit());
  };

  return {
    pose,
    place,
    setDebugPose: (next) => {
      debugPose = next;
    },
    hasDebugPose: () => debugPose !== null,
  };
};

// The 2D overlays read these; write them only when they change.
const createStageWriter = (stage: HTMLElement): ((state: SceneState) => void) => {
  const written = { stamp: "", input: "", step: "" };

  return (state) => {
    const stamp = state.stamp.on.toFixed(3);

    if (stamp !== written.stamp) {
      written.stamp = stamp;
      stage.style.setProperty("--wt-stamp", stamp);
    }

    const input = state.act.on.toFixed(3);

    if (input !== written.input) {
      written.input = input;
      stage.style.setProperty("--wt-input", input);
    }

    const { keys, click } = state.act;
    const step = String(keys >= 2.5 ? 5 : click > 0.05 ? 4 : state.world.cursor > 0.05 ? 3 : Math.round(keys));

    if (step !== written.step) {
      written.step = step;
      stage.dataset.step = step;
    }
  };
};

const setPostEffects = (post: Post, pose: CameraPose, state: SceneState, mindVisible: boolean): void => {
  const dim = state.world.dim;
  // The miniature look is for wide world shots (the lens of the game camera has none);
  // close-ups keep more in focus.
  const wide = 0.35 + 0.65 * THREE.MathUtils.smoothstep(pose.size, 5, 10);

  post.setMiniature((1 - dim) * THREE.MathUtils.smoothstep(pose.fov, 12, 24) * wide);

  // Only the mind and the marks drawn on the world (the footprint, the
  // click) are bright enough to bloom; the world on its own never is.
  const click = state.act.click;
  const bright = mindVisible || state.world.ghost > 0.005 || (click > 0.005 && click < 0.995);

  post.setBloom(bright ? 0.55 + 0.75 * dim : 0);
};

const isMindVisible = (state: SceneState): boolean =>
  state.reading.on > 0.001 ||
  state.card.on > 0.01 ||
  state.decide.on > 0.01;

/** Whether the village is what the reader looks at: lit, with nothing of the mind over it. */
const isVillageLive = (state: SceneState): boolean => state.world.dim < 0.01 && !isMindVisible(state);

type DebugParts = {
  renderer: THREE.WebGLRenderer;
  camera: THREE.Camera;
  size: Readonly<ViewSize>;
  world: World;
  render: Render;
  setPose: DebugHooks["setPose"];
  setCentred: DebugHooks["setCentred"];
  info: DebugHooks["info"];
};

const createDebugHooks = ({ renderer, camera, size, world, render, setPose, setCentred, info }: DebugParts): DebugHooks => ({
  setPose,
  setCentred,
  selectables: () =>
    world.selectables.map(({ kind, at, top }) => {
      const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);
      const v = new THREE.Vector3(at.x, 0, at.z).addScaledVector(up, top / 2).project(camera);

      return { kind, x: Math.round((v.x * 0.5 + 0.5) * size.width), y: Math.round((-v.y * 0.5 + 0.5) * size.height) };
    }),
  bench: (frames) => {
    const gl = renderer.getContext();
    const pixel = new Uint8Array(4);
    const sync = (): void => gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);

    render(1 / 60, true);
    sync();

    const t0 = performance.now();

    for (let i = 0; i < frames; i++) {
      render(1 / 60, true);
    }

    sync();

    return (performance.now() - t0) / frames;
  },
  info,
});

export const mountScene = async ({ view, stage, assets, progress }: MountOptions): Promise<SceneHandle> => {
  const data: TurnData = turn;

  stage.style.setProperty("--wt-reveal", `${REVEAL_FADE_MS}ms`);

  // Canvas text in the scene uses the site's mono face; wait for it.
  await document.fonts.ready;

  const mono = getComputedStyle(stage).getPropertyValue("--font-mono").trim() || "ui-monospace, monospace";
  const small = window.matchMedia(SMALL_SCREEN).matches;
  const art = await loadArt(assets, small);

  const renderer = createRenderer(art.hud);

  view.append(renderer.domElement);

  const labels = createLabels(view);

  const { scene, camera, layout, world, game, mindRoot, board, feed, detections, stack, mind, flow, decide } = assembleScene(
    renderer,
    data,
    art,
    labels,
    mono,
    small,
  );

  const [, , green] = layout.spots;
  const spots = spread(layout.spots);
  const groundPoint = (p: GroundPoint): THREE.Vector3 => new THREE.Vector3(p.x, 0, p.z);
  const overlays = createOverlays(data, board, detections, labels, {
    root: scene,
    cursorPath: [groundPoint(layout.cursorStart), ...layout.spots.map(groundPoint)],
    ledgerAt: new THREE.Vector3(green.x, 1.6, green.z),
    green: groundPoint(green),
  });

  const atStation = createStationPoser(mind.station);
  const widePoses = createWidePoses({
    layout,
    game,
    board,
    atStation,
    spots: { ...spots, green },
  });
  const narrowPoses = createNarrowPoses(widePoses, board, atStation);

  let narrow = false;
  let poses = widePoses;
  const state = createState(poses.hero);

  const scrubber = createScrubber(state, poses, progress);

  const setNarrow = (on: boolean): void => {
    if (on === narrow) {
      return;
    }

    narrow = on;
    poses = on ? narrowPoses : widePoses;
    overlays.setNarrow(on);
    scrubber.rebuild(poses);
  };

  const post = createPost(renderer, scene, camera, small);

  const framing = createFraming(camera);
  const viewport = createViewport({ view, renderer, post, framing, small });
  const { size } = viewport;

  viewport.resize();

  const debugStage: DebugStage = stage;
  const pointer: Pointer = { x: 0, y: 0, sx: 0, sy: 0, lastMouse: Number.NEGATIVE_INFINITY };
  let clock = 0;
  let frames = 0;
  const ghostAt = new THREE.Vector3();

  const director = createCameraDirector({
    camera,
    state,
    pointer,
    framing,
    size,
    small,
    start: poses.hero,
  });
  const writeStage = createStageWriter(stage);

  const isActive = (now: number): boolean =>
    scrubber.isSettling() || clock < REVEAL || now - pointer.lastMouse < POINTER_ACTIVE || director.hasDebugPose();

  const selection = createSelection({
    canvas: renderer.domElement,
    stage,
    root: scene,
    camera,
    world,
    labels,
    wake: () => {
      loop.wake();
    },
  });

  const updateParts = (time: number): void => {
    const light = 1 - 0.9 * state.world.dim;

    overlays.cursorAt(state.world.cursor, ghostAt);
    decide.update(state, time, light, size.halfPixels);

    world.update(time, camera, {
      light,
      ghost: state.world.ghost,
      ghostX: ghostAt.x,
      ghostZ: ghostAt.z,
      ghostOk: state.world.cursor > 2.5,
      placed: state.act.placed > 0.5,
      build: state.world.build,
      builder: { on: state.action.entered > 0.5, walk: state.world.walk, building: state.world.build < HOUSE_BUILT },
      builderSelected: state.act.on > 0.5 && state.act.keys < 2.5,
    });

    board.update(state);
    detections.update(state);
    stack.update(state.stack);
    mind.update(state);
    flow.update(state, size.halfPixels);
    overlays.update(state);
    mindRoot.visible = isMindVisible(state);
    // The population is at its limit until the new house stands.
    selection.update({ time, live: isVillageLive(state), needsHouses: state.world.build < HOUSE_BUILT });
  };

  let published = false;

  /** What the detector sees now, and what the act and deliberate loops get. */
  const updatePerception = (time: number): void => {
    if (state.stack.unfold > 0 && state.stack.glass * state.stack.alpha > 0.002 && feed.update(time)) {
      stack.setHead(detections.current());
    }

    const publishes = state.sheets.lift > 0;

    // The published frame is frozen: later steps of the villagers do not reach it.
    if (publishes && !published) {
      mind.setPublished(detections.current());
    }

    published = publishes;
  };

  let markShown = (): void => {};

  const shown = new Promise<void>((resolve) => {
    markShown = resolve;
  });

  const render: Render = (delta, active) => {
    frames++;
    renderer.info.reset();

    if (frames > WARM_UP_FRAMES) {
      clock += delta;
      markShown();
    }

    const time = clock;

    if (active) {
      viewport.noteFrameTime(delta);
    }

    const progress = scrubber.advance(delta);

    debugStage.wtProgress = progress;
    framing.setHeroWeight(1 - THREE.MathUtils.smoothstep(progress, HERO_FADE_START, HERO_FADE_END));
    framing.apply(size.width, size.height);

    director.place(time, delta, progress);
    updateParts(time);
    updatePerception(time);
    writeStage(state);
    setPostEffects(post, director.pose, state, mindRoot.visible);
    post.render(delta);
    labels.update(camera, size.width, size.height);
  };

  const loop = createFrameLoop(stage, isActive, render);
  const resizeObserver = new ResizeObserver(() => {
    viewport.resize();
    loop.wake();
  });

  resizeObserver.observe(view);

  const stopListening = listenToInput(pointer, loop.wake);

  debugStage.wtDebug = createDebugHooks({
    renderer,
    camera,
    size,
    world,
    render,
    setPose: (pose) => {
      director.setDebugPose(pose);
      loop.wake();
    },
    setCentred: (on) => {
      framing.setCentred(on);
      framing.apply(size.width, size.height);
      loop.wake();
    },
    info: () => ({
      frames,
      narrow,
      dpr: renderer.getPixelRatio(),
      calls: renderer.info.render.calls,
      triangles: renderer.info.render.triangles,
      gameSize: game.size,
      poses,
      villagers: world.villagerCheck(),
    }),
  });

  render(1 / 60, true);
  loop.start();

  return {
    setProgress: (progress) => {
      scrubber.setTarget(progress);
      loop.wake();
    },
    setSafe: (area, areas) => {
      framing.setSafe(area, areas?.hero ?? area);
      setNarrow(Boolean(areas?.stacked) || area.right - area.left < NARROW_WIDTH);
      labels.setInsetTop(area.top);
      framing.apply(size.width, size.height);
      loop.wake();
    },
    shown,
    dispose: () => {
      loop.dispose();
      resizeObserver.disconnect();
      stopListening();
      selection.dispose();
      scrubber.dispose();
      feed.dispose();
      post.dispose();
      renderer.dispose();
      renderer.domElement.remove();
      labels.dispose();
    },
  };
};
