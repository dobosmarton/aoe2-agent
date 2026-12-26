import * as THREE from "three";

import { categoryColor } from "../categories";
import { CATALOG, type Fact, TURN_FACTS } from "../chapters";
import { ACCENT, canvasTexture, createCanvas, createSheet, GOLD, INK, MUTED, roundRectPath, type Sheet } from "./card";
import { easeInOutCubic, easeOutBack } from "./easing";
import { fatSegments, lineMaterial, loop } from "./lines";
import { linkStrength } from "./ruling";
import type { TurnData, TurnEntity } from "./types";

// Publish: three sheets lift off the village (the boxes, the track IDs, the HUD readings),
// shrink and stack into one sealed Perception plate: a glass card that shows the box
// layout and the readings, stamped with the capture it came from. The plate then glides
// on to the decision loops.

/** Texture width of the three sheets, px. */
const SHEET_PX = 1024;
const PLATE_PX = { w: 1200, h: 720 };
/** The plate, in mind units. */
export const PLATE_W = 7.2;
export const PLATE_H = (PLATE_W * PLATE_PX.h) / PLATE_PX.w;
/** The plate's readings: the first line's baseline, the line pitch and the label column, px. */
const READINGS_PX = { top: 156, pitch: 56, left: 536, right: PLATE_PX.w - 48 };
/** How far each sheet lifts straight off the village before it flies to the plate. */
const LIFT = 1.6;
const LIFT_STEP = 0.5;
/** Each sheet starts this much later than the one before (in `lift` units). */
const SHEET_STAGGER = 0.22;

export type PublishBoard = { W: number; H: number; hudCentre: THREE.Vector3; hudSize: THREE.Vector2 };

export type PublishState = {
  /** Runs the three sheets, 0..1. */
  lift: number;
  /** Shows the plate. */
  seal: number;
  /** Carries the plate to its dock. */
  travel: number;
  /** Lights the readings that rule actions out (Decide). */
  filter: number;
  on: number;
};

export type PublishAnchors = {
  /** The window's centre and its scale. */
  board: THREE.Vector3;
  scale: number;
  /** Where the plate seals. */
  plate: THREE.Vector3;
  way: THREE.Curve<THREE.Vector3>;
  /** The plate's scale at the end of its way. */
  dockScale: number;
};

export type Publish = {
  group: THREE.Group;
  plate: THREE.Object3D;
  update: (s: PublishState, at: PublishAnchors) => void;
  /** Draws these detections on the sheets and the plate. */
  draw: (entities: readonly TurnEntity[]) => void;
  /** Writes the right end of the plate's line for `fact` in world coordinates. */
  factAt: (fact: Fact, out: THREE.Vector3) => THREE.Vector3;
};

type Reading = { name: string; value: string; fact?: Fact };

type FlyingSheet = Sheet & { from: THREE.Vector3; targetScale: number };

type Draw = (g: CanvasRenderingContext2D, entities: readonly TurnEntity[]) => void;

/** A canvas texture that can be drawn again. */
const createDrawing = (w: number, h: number, draw: Draw): { texture: THREE.CanvasTexture; draw: (entities: readonly TurnEntity[]) => void } => {
  const [canvas, g] = createCanvas(w, h);
  const texture = canvasTexture(canvas);

  return {
    texture,
    draw: (entities) => {
      g.clearRect(0, 0, w, h);
      draw(g, entities);
      texture.needsUpdate = true;
    },
  };
};

const drawBoxSheet = (g: CanvasRenderingContext2D, entities: readonly TurnEntity[], w: number, h: number): void => {
  g.lineWidth = 3;

  for (const e of entities) {
    g.strokeStyle = categoryColor(e.cat);
    g.strokeRect(e.x * w, e.y * h, e.w * w, e.h * h);
  }
};

const drawTrackSheet = (g: CanvasRenderingContext2D, units: readonly TurnEntity[], w: number, h: number, mono: string): void => {
  g.font = `600 15px ${mono}`;
  g.textBaseline = "middle";

  units.forEach((e, i) => {
    const id = String(3 + ((i * 37) % 97));
    const x = (e.x + e.w / 2) * w;
    const y = e.y * h - 4;
    const tagW = g.measureText(id).width + 10;

    g.fillStyle = "rgba(4, 10, 24, 0.85)";
    roundRectPath(g, x - tagW / 2, y - 10, tagW, 20, 4);
    g.fill();
    g.strokeStyle = ACCENT;
    g.lineWidth = 1.5;
    g.stroke();

    g.fillStyle = ACCENT;
    g.textAlign = "center";
    g.fillText(id, x, y + 1);
  });
};

const drawHudSheet = (values: readonly (string | number)[], w: number, h: number, mono: string): HTMLCanvasElement => {
  const [c, g] = createCanvas(w, h);

  g.font = `700 ${Math.round(h * 0.42)}px ${mono}`;
  g.textBaseline = "middle";
  g.fillStyle = GOLD;
  values.forEach((v, i) => g.fillText(String(v), 20 + i * (w / values.length), h / 2));

  return c;
};

const plateReadings = (data: TurnData, tracked: number): Reading[] => {
  const r = data.hud.readings;

  return [
    { name: "entities", value: `${data.entities.length} boxes`, fact: "entities" },
    { name: "tracked", value: `${tracked} villagers` },
    { name: "wood", value: String(r.wood) },
    { name: "food", value: String(r.food) },
    { name: "gold · stone", value: `${r.gold} · ${r.stone}` },
    { name: "population", value: String(r.population), fact: "population" },
    { name: "idle villagers", value: String(r.idle_count), fact: "idle" },
    { name: "age", value: String(r.age) },
    { name: "alarm", value: "none" },
  ];
};

const drawPlate = (
  g: CanvasRenderingContext2D,
  entities: readonly TurnEntity[],
  readings: readonly Reading[],
  board: PublishBoard,
  mono: string,
): void => {
  const { w: PW, h: PH } = PLATE_PX;

  g.fillStyle = "rgba(5, 10, 24, 0.94)";
  roundRectPath(g, 4, 4, PW - 8, PH - 8, 28);
  g.fill();
  g.strokeStyle = "rgba(124, 196, 255, 0.9)";
  g.lineWidth = 3;
  g.stroke();

  g.textBaseline = "alphabetic";
  g.font = `600 30px ${mono}`;
  g.fillStyle = ACCENT;
  g.fillText("PERCEPTION", 48, 76);
  g.font = `400 26px ${mono}`;
  g.fillStyle = MUTED;
  g.textAlign = "right";
  g.fillText(`capture ${TURN_FACTS.captureId} · frozen`, PW - 48, 76);
  g.textAlign = "left";

  // The box layout, as a small map.
  const mx = 48;
  const my = 124;
  const mw = 440;
  const mh = Math.round((mw * board.H) / board.W);

  g.fillStyle = "rgba(12, 22, 44, 1)";
  roundRectPath(g, mx, my, mw, mh, 10);
  g.fill();
  g.lineWidth = 2;

  for (const e of entities) {
    g.strokeStyle = categoryColor(e.cat);
    g.strokeRect(mx + e.x * mw, my + e.y * mh, Math.max(3, e.w * mw), Math.max(3, e.h * mh));
  }

  readings.forEach(({ name, value }, i) => {
    const y = READINGS_PX.top + i * READINGS_PX.pitch;

    g.font = `400 34px ${mono}`;
    g.fillStyle = MUTED;
    g.fillText(name, READINGS_PX.left, y);

    g.font = `600 36px ${mono}`;
    g.fillStyle = INK;
    g.textAlign = "right";
    g.fillText(value, READINGS_PX.right, y);
    g.textAlign = "left";
  });

  g.font = `400 26px ${mono}`;
  g.fillStyle = MUTED;
  g.fillText("FramePipe → act loop", mx, PH - 100);
  g.fillText("          → deliberate loop", mx, PH - 60);
};

type FactMark = { material: ReturnType<typeof lineMaterial>; ranks: number[] };

/** A plate line's centre height, in the plate's local coordinates. */
const readingY = (index: number): number => (0.5 - (READINGS_PX.top + index * READINGS_PX.pitch - 12) / PLATE_PX.h) * PLATE_H;

const plateX = (px: number): number => (px / PLATE_PX.w - 0.5) * PLATE_W;

/** A frame round each plate line that rules an action out; it lights with the links to those actions. */
const createFactMarks = (readings: readonly Reading[], plate: THREE.Object3D): FactMark[] => {
  const ruledOut = CATALOG.flatMap((entry) => ("ruledOutBy" in entry ? [entry.ruledOutBy] : []));
  const left = plateX(READINGS_PX.left - 14);
  const right = plateX(READINGS_PX.right + 14);
  const half = (READINGS_PX.pitch / 2 / PLATE_PX.h) * PLATE_H * 0.92;

  return readings.flatMap(({ fact }, i) => {
    if (!fact) {
      return [];
    }

    const y = readingY(i);
    const corners = [
      new THREE.Vector3(left, y - half, 0.02),
      new THREE.Vector3(right, y - half, 0.02),
      new THREE.Vector3(right, y + half, 0.02),
      new THREE.Vector3(left, y + half, 0.02),
    ];
    const material = lineMaterial({ color: new THREE.Color(2.0, 0.75, 0.85), width: 1.5, opacity: 0 });
    const mark = fatSegments(loop(corners), material);

    mark.renderOrder = 9;
    plate.add(mark);

    return [{ material, ranks: ruledOut.flatMap((name, rank) => (name === fact ? [rank] : [])) }];
  });
};

export const createPublish = (data: TurnData, mono: string, board: PublishBoard): Publish => {
  const group = new THREE.Group();
  const r = data.hud.readings;
  const isUnit = (e: TurnEntity): boolean => e.cat === "unit";

  const sheetH = Math.round((SHEET_PX * board.H) / board.W);
  const hudH = Math.round((SHEET_PX * board.hudSize.y) / board.hudSize.x);
  const frameScale = (PLATE_W * 0.45) / board.W;
  const boxDrawing = createDrawing(SHEET_PX, sheetH, (g, entities) => drawBoxSheet(g, entities, SHEET_PX, sheetH));
  const trackDrawing = createDrawing(SHEET_PX, sheetH, (g, entities) => drawTrackSheet(g, entities.filter(isUnit), SHEET_PX, sheetH, mono));
  const sheets: FlyingSheet[] = [
    {
      ...createSheet(boxDrawing.texture, board.W, board.H),
      from: new THREE.Vector3(0, 0, 0.06),
      targetScale: frameScale,
    },
    {
      ...createSheet(trackDrawing.texture, board.W, board.H),
      from: new THREE.Vector3(0, 0, 0.08),
      targetScale: frameScale,
    },
    {
      ...createSheet(
        canvasTexture(drawHudSheet([r.wood, r.food, r.gold, r.stone, r.population, r.age], SHEET_PX, hudH, mono)),
        board.hudSize.x,
        board.hudSize.y,
      ),
      from: board.hudCentre.clone().setZ(0.1),
      targetScale: (PLATE_W * 0.4) / board.hudSize.x,
    },
  ];

  for (const s of sheets) {
    group.add(s.mesh);
  }

  const readings = plateReadings(data, data.entities.filter(isUnit).length);
  const plateDrawing = createDrawing(PLATE_PX.w, PLATE_PX.h, (g, entities) => drawPlate(g, entities, readings, board, mono));
  const plate = createSheet(plateDrawing.texture, PLATE_W, PLATE_H);

  const draw: Publish["draw"] = (entities) => {
    for (const drawing of [boxDrawing, trackDrawing, plateDrawing]) {
      drawing.draw(entities);
    }
  };

  draw(data.entities);

  plate.mesh.renderOrder = 8;
  group.add(plate.mesh);

  const factMarks = createFactMarks(readings, plate.mesh);

  const factAt = (fact: Fact, out: THREE.Vector3): THREE.Vector3 => {
    const index = readings.findIndex((reading) => reading.fact === fact);

    return plate.mesh.localToWorld(out.set(plateX(READINGS_PX.right + 14), readingY(index), 0.02));
  };

  const start = new THREE.Vector3();
  const lifted = new THREE.Vector3();

  const updateSheet = (sheet: FlyingSheet, i: number, s: PublishState, at: PublishAnchors): void => {
    const t = THREE.MathUtils.clamp(s.lift * 1.5 - i * SHEET_STAGGER, 0, 1);
    const e = easeInOutCubic(t);

    start.copy(sheet.from).multiplyScalar(at.scale).add(at.board);
    // Lift straight off the village, then fly to the plate.
    lifted.copy(start).setZ(start.z + LIFT + i * LIFT_STEP);

    const p = sheet.mesh.position;

    if (e < 0.3) {
      p.lerpVectors(start, lifted, e / 0.3);
    } else {
      p.lerpVectors(lifted, at.plate, (e - 0.3) / 0.7);
    }

    sheet.mesh.scale.setScalar(THREE.MathUtils.lerp(at.scale, sheet.targetScale, Math.max(0, (e - 0.25) / 0.75)));
    sheet.uniforms.uOpacity.value = s.on * THREE.MathUtils.smoothstep(t, 0, 0.12) * (1 - THREE.MathUtils.smoothstep(t, 0.82, 1));
    sheet.uniforms.uGlow.value = 1.2 + 0.6 * Math.sin(t * Math.PI);
  };

  const updatePlate = (s: PublishState, at: PublishAnchors): void => {
    const seal = THREE.MathUtils.clamp(s.seal, 0, 1);

    if (s.travel > 0) {
      at.way.getPointAt(s.travel, plate.mesh.position);
    } else {
      plate.mesh.position.copy(at.plate);
    }

    plate.mesh.scale.setScalar((0.82 + 0.18 * easeOutBack(seal)) * THREE.MathUtils.lerp(1, at.dockScale, s.travel));
    plate.uniforms.uOpacity.value = s.on * THREE.MathUtils.smoothstep(seal, 0, 0.4);
    // A flash on the rim as it seals.
    plate.uniforms.uGlow.value = 1 + 0.8 * Math.max(0, 1 - Math.abs(seal - 0.5) * 3);
    plate.mesh.visible = seal > 0.001;

    for (const { material, ranks } of factMarks) {
      material.opacity = s.on * Math.max(...ranks.map((rank) => linkStrength(s.filter, rank)));
    }
  };

  const update = (s: PublishState, at: PublishAnchors): void => {
    group.visible = s.on > 0.002 && (s.lift > 0.001 || s.seal > 0.001);
    sheets.forEach((sheet, i) => updateSheet(sheet, i, s, at));
    updatePlate(s, at);
  };

  return { group, plate: plate.mesh, update, draw, factAt };
};
