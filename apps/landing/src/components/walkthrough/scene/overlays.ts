import * as THREE from "three";

import { type Board, fieldRead } from "./board";
import type { Detections } from "./detections";
import { easeOutCubic } from "./easing";
import { childOf, el, type Labels } from "./labels";
import { fatSegments, lineMaterial, loop } from "./lines";
import type { SceneState } from "./timeline";
import type { TurnData, TurnEntity } from "./types";

// The text of the Detect, Read the HUD, Act and Verify chapters (screen-space labels,
// labels.ts; Decide has its own in decide.ts), and the marks the Act chapter draws on
// the ground: the house's footprint and the click.

// Labelled entities: one or two of each kind, so the labels spread over the frame.
const LABEL_CLASSES = ["town_center", "mill", "house", "farm", "tree", "gold_mine", "stone_mine", "deer", "villager", "villager"];
/** Phones show the first few labels only (`is-minor` hides the rest there). */
const PHONE_LABELS = 5;
// Gaps between boxes are measured as fractions of the frame width.
/** Least gap between a labelled box and boxes of other classes. */
const CLEARANCE = 0.006;
/** The room a label takes on a phone, where it is largest against the village: fractions of the frame's width and height. */
const LABEL_ROOM = { width: 0.26, height: 0.12 };
const RIPPLE_SEGMENTS = 64;

type Placing = { offset: [number, number]; align: [number, number] };

const LEDGER_BESIDE: Placing = { offset: [56, -40], align: [0, 1] };
const LEDGER_ABOVE: Placing = { offset: [0, -64], align: [0.5, 1] };

type Anchors = {
  /** Scene root, for the marks that live in world coordinates. */
  root: THREE.Object3D;
  /** Cursor path in the world: a start point, then the three hovered spots. */
  cursorPath: THREE.Vector3[];
  ledgerAt: THREE.Vector3;
  green: THREE.Vector3;
};

export type Overlays = {
  update: (state: SceneState) => void;
  /** Point on the cursor path: 0 is the start, 1 to 3 the hovered spots. */
  cursorAt: (t: number, out: THREE.Vector3) => THREE.Vector3;
  /** Narrow views: the HUD chips alternate between two rows, the ledger sits above the house instead of beside it. */
  setNarrow: (on: boolean) => void;
};

const confidence = (e: TurnEntity): string => (e.conf == null ? "" : e.conf.toFixed(2));

// Detect: class labels on a few boxes, and the count. Each class is labelled on a
// detection that stands clear of boxes of other classes: a stone pile at the edge of
// a forest shares the forest's colour, and a label there would seem to name the trees.
const createDetectLabels = (data: TurnData, board: Board, detections: Detections, labels: Labels): ((state: SceneState) => void) => {
  const gap = (a: TurnEntity, b: TurnEntity): number => {
    const dx = Math.max(0, Math.max(a.x, b.x) - Math.min(a.x + a.w, b.x + b.w));
    const dy = Math.max(0, Math.max(a.y, b.y) - Math.min(a.y + a.h, b.y + b.h));

    return Math.hypot(dx, dy * (data.frame.height / data.frame.width));
  };

  const clearance = (e: TurnEntity): number => Math.min(1, ...detections.shown.filter((o) => o.cls !== e.cls).map((o) => gap(e, o)));
  const used = new Set<string>();
  const chosen: TurnEntity[] = [];
  const entityLabels = LABEL_CLASSES.flatMap((cls, i) => {
    const candidates = detections.shown.filter((e) => e.cls === cls && !used.has(e.id));
    // The most confident of those clear of other classes and of the labels already
    // placed; then the clearest away from those labels; then the clearest.
    const labelsMeet = (a: TurnEntity, b: TurnEntity): boolean =>
      Math.abs(a.x - b.x) < LABEL_ROOM.width && Math.abs(a.y - b.y) < LABEL_ROOM.height;
    const apart = (e: TurnEntity): boolean => chosen.every((c) => !labelsMeet(e, c));
    const score = (e: TurnEntity): number => {
      if (!apart(e)) {
        return clearance(e);
      }

      return clearance(e) > CLEARANCE ? 2 + (e.conf ?? 0) : 1 + clearance(e);
    };
    const entity = candidates.sort((a, b) => score(b) - score(a)).at(0);

    if (!entity) {
      return [];
    }

    used.add(entity.id);
    chosen.push(entity);

    const minor = i >= PHONE_LABELS ? " is-minor" : "";
    const label = labels.add(el(`wt3d-det wt3d-cat-${entity.cat}${minor}`, `${entity.cls.replace(/_/g, " ")} <b>${confidence(entity)}</b>`), {
      at: (out) => detections.topLeft(entity, out),
      offset: [0, -1],
      align: [0, 1],
    });

    return [label];
  });
  const counterValue = el("wt3d-count", `<b>0</b><span>boxes · 65 classes</span>`);
  const counterNumber = childOf(counterValue, "b");
  let counted = -1;
  const counter = labels.add(counterValue, {
    at: (out) => board.group.localToWorld(out.set(-board.W / 2 - 0.3, board.H / 2, 0)),
    offset: [0, -10],
    align: [0, 1],
  });

  return (state) => {
    // Labels arrive with their boxes.
    for (const label of entityLabels) {
      label.opacity = state.boxes.labels * state.boxes.alpha;
    }

    const count = detections.landedCount();

    if (count !== counted) {
      counted = count;
      counterNumber.textContent = String(count);
    }

    counter.opacity = count > 0 ? state.boxes.count : 0;
  };
};

// Read the HUD: one chip per field, its value ticking up.
const createHudChips = (data: TurnData, board: Board, labels: Labels): ((state: SceneState, narrow: boolean) => void) => {
  const chips = Object.entries(board.fieldCenters).flatMap(([name, centre]) => {
    // The data keeps only the readings that were read.
    if (!Object.hasOwn(data.hud.readings, name)) {
      return [];
    }

    const reading = data.hud.readings[name];

    const element = el("wt3d-chip", `<span>${name}</span><b>0</b>`);
    const value = childOf(element, "b");
    const label = labels.add(element, {
      at: (out) => board.hud.localToWorld(out.copy(centre)),
      offset: [0, -8],
      align: [0.5, 1],
      keepInView: 4,
    });
    const target = Number(reading);

    return [{ label, value, reading: String(reading), target: Number.isFinite(target) ? target : null, shown: "" }];
  });

  // Chips lift in a row, then each value counts up.
  return (state, narrow) =>
    chips.forEach((chip, i) => {
      const t = fieldRead(state.hud.values, i);

      chip.label.opacity = Math.min(1, t * 3) * THREE.MathUtils.clamp(1 - state.sheets.lift * 5, 0, 1);

      const row = narrow && i % 2 === 1 ? -((chip.label.size?.[1] ?? 24) + 4) : 0;

      chip.label.shift[1] = (1 - easeOutCubic(t * 2)) * 10 + row;

      const text = chip.target == null ? (t > 0.5 ? chip.reading : "·") : String(Math.round(chip.target * easeOutCubic(t)));

      if (text !== chip.shown) {
        chip.value.textContent = text;
        chip.shown = text;
      }
    });
};

// Act: the cursor, the house's footprint under it, the click.
const createActMarks = (labels: Labels, anchors: Anchors): Pick<Overlays, "update" | "cursorAt"> => {
  const cursorElement = el("wt3d-cursor", `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 3l14 8-6.5 1.5L10 19z" /></svg>`);
  const cursorPoint = new THREE.Vector3();
  const cursor = labels.add(cursorElement, { at: (out) => out.copy(cursorPoint), offset: [-4, -3], align: [0, 0] });

  const marks = new THREE.Group();

  anchors.root.add(marks);

  // The 2 x 2 tile footprint of a house, on the ground under the cursor.
  const footprintMaterial = lineMaterial({ color: new THREE.Color(2.2, 0.5, 0.45), width: 2, opacity: 0 });
  const footprint = fatSegments(
    loop([new THREE.Vector3(-1, 0.04, -1), new THREE.Vector3(1, 0.04, -1), new THREE.Vector3(1, 0.04, 1), new THREE.Vector3(-1, 0.04, 1)]),
    footprintMaterial,
  );
  const footprintFillMaterial = new THREE.MeshBasicMaterial({ color: "#ff5a4a", transparent: true, opacity: 0, depthWrite: false });
  const footprintFill = new THREE.Mesh(new THREE.PlaneGeometry(2, 2).rotateX(-Math.PI / 2).translate(0, 0.03, 0), footprintFillMaterial);

  marks.add(footprint, footprintFill);

  // The click: a ring spreading on the ground.
  const ring = Array.from({ length: RIPPLE_SEGMENTS }, (_, k) => {
    const a = (k / RIPPLE_SEGMENTS) * Math.PI * 2;

    return new THREE.Vector3(Math.cos(a), 0.05, Math.sin(a));
  });
  const rippleMaterial = lineMaterial({ color: new THREE.Color(0.8, 2.4, 1.2), width: 2.5, opacity: 0 });
  const ripple = fatSegments(loop(ring), rippleMaterial);

  ripple.position.copy(anchors.green);
  marks.add(ripple);

  const path = anchors.cursorPath;

  const cursorAt = (t: number, out: THREE.Vector3): THREE.Vector3 => {
    const along = THREE.MathUtils.clamp(t, 0, 3);
    const leg = Math.min(2, Math.floor(along));
    const f = along - leg;

    // Ease into each spot, so the cursor settles where it reads the preview.
    return out.lerpVectors(path[leg], path[leg + 1], THREE.MathUtils.smoothstep(f, 0, 1));
  };

  const update = (state: SceneState): void => {
    cursorAt(state.world.cursor, cursorPoint);
    // It has done its work once the builder is on the way, and would hide the site.
    cursor.opacity = state.act.on * Math.min(1, state.world.cursor * 4) * (1 - state.world.walk);
    cursorElement.classList.toggle("is-click", state.act.click > 0.05 && state.act.click < 0.95);

    const ghost = state.world.ghost;

    footprint.position.copy(cursorPoint).setY(0);
    footprintFill.position.copy(footprint.position);

    const ok = state.world.cursor > 2.5;

    footprintMaterial.color.setRGB(ok ? 0.5 : 2.2, ok ? 2.2 : 0.5, ok ? 0.8 : 0.45);
    footprintFillMaterial.color.set(ok ? "#5cff8a" : "#ff5a4a");
    footprintMaterial.opacity = ghost;
    footprintFillMaterial.opacity = ghost * 0.18;
    footprint.visible = footprintFill.visible = ghost > 0.01;

    const click = state.act.click;

    ripple.visible = click > 0.01 && click < 0.99;
    ripple.scale.setScalar(0.6 + 2.2 * easeOutCubic(click));
    rippleMaterial.opacity = 1 - click;
  };

  return { update, cursorAt };
};

// Verify: the ledger beside the new house, one line at a time.
const createLedger = (data: TurnData, labels: Labels, anchors: Anchors): Pick<Overlays, "update" | "setNarrow"> => {
  const wood = Number(data.hud.readings.wood);
  const [popNow, popCap] = String(data.hud.readings.population).split("/");
  const ledgerElement = el(
    "wt3d-card wt3d-ledger",
    `<p class="wt3d-card-title">Action ledger</p>
     <p class="wt3d-ledger-op"><code>build_house</code></p>
     <ol>
       <li><b>pending</b><span>wood ${wood} at the click</span></li>
       <li><b>purchased</b><span>wood ${wood - 25}, 25 spent</span></li>
       <li><b>confirmed</b><span>population ${popNow}/${popCap} → ${popNow}/${Number(popCap) + 5}</span></li>
     </ol>`,
  );
  const ledger = labels.add(ledgerElement, {
    at: (out) => out.copy(anchors.ledgerAt),
    ...LEDGER_BESIDE,
    leader: true,
    keepInView: 8,
  });
  const ledgerRows = [...ledgerElement.querySelectorAll<HTMLElement>("li")].map((row) => ({ row, state: "" }));

  const setNarrow = (on: boolean): void => {
    ledger.options.offset = on ? LEDGER_ABOVE.offset : LEDGER_BESIDE.offset;
    ledger.options.align = on ? LEDGER_ABOVE.align : LEDGER_BESIDE.align;
  };

  const update = (state: SceneState): void => {
    ledger.opacity = state.verify.on;
    ledger.shift[1] = (1 - easeOutCubic(state.verify.on)) * 10;

    ledgerRows.forEach((r, i) => {
      const rowState = state.verify.status >= i + 1.5 ? "done" : state.verify.status >= i + 0.5 ? "current" : "";

      if (rowState === r.state) {
        return;
      }

      r.state = rowState;
      r.row.classList.toggle("is-done", rowState === "done");
      r.row.classList.toggle("is-current", rowState === "current");
      r.row.style.opacity = rowState ? "1" : "0.3";
    });
  };

  return { update, setNarrow };
};

export const createOverlays = (data: TurnData, board: Board, detections: Detections, labels: Labels, anchors: Anchors): Overlays => {
  const updateDetect = createDetectLabels(data, board, detections, labels);
  const updateHud = createHudChips(data, board, labels);
  const act = createActMarks(labels, anchors);
  const ledger = createLedger(data, labels, anchors);

  let narrow = false;

  const setNarrow = (on: boolean): void => {
    narrow = on;
    ledger.setNarrow(on);
  };

  const update = (state: SceneState): void => {
    updateDetect(state);
    updateHud(state, narrow);
    act.update(state);
    ledger.update(state);
  };

  return { update, cursorAt: act.cursorAt, setNarrow };
};
