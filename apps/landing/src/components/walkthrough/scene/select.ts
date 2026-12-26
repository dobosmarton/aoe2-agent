import * as THREE from "three";

import { el, type Labels } from "./labels";
import { createOutline } from "./outline";
import { createPanel } from "./panel";
import { OBJECTS, type Selectable } from "./selectable";
import type { SpriteHandle, ViewPoint } from "./sprites";
import type { World } from "./world";

// Selection, as in the game: a click on a villager, building, field, animal, tree or
// mine outlines it on the ground, puts a health bar over it and shows the game's panel
// for it (panel.ts). Nothing can be commanded. A click on open ground or Escape clears it.

/** CSS px by which a click can miss a unit, with a mouse and with a finger. */
const MOUSE_REACH = 6;
const TOUCH_REACH = 22;
/** How much lighter the object under the pointer is drawn. */
const HOVER_LIGHT = 1.35;

type SelectionParts = {
  canvas: HTMLElement;
  stage: HTMLElement;
  /** Scene root, for the outline. */
  root: THREE.Object3D;
  camera: THREE.Camera;
  world: World;
  labels: Labels;
  /** Draws soon. */
  wake: () => void;
};

export type SelectionState = {
  time: number;
  /** The village is the live view: nothing of the mind covers it. */
  live: boolean;
  needsHouses: boolean;
};

export type Selection = {
  update: (state: SelectionState) => void;
  dispose: () => void;
};

/** Built, and not the see-through placement preview. */
const isStanding = (handle: SpriteHandle): boolean => handle.visible && handle.alpha >= 1;

const isUnit = ({ kind, outline }: Selectable): boolean => outline.shape === "circle" && OBJECTS[kind].health > 0;

const isInOutline = ({ at, outline }: Selectable, p: THREE.Vector3): boolean => {
  const dx = Math.abs(p.x - at.x);
  const dz = Math.abs(p.z - at.z);

  return outline.shape === "circle" ? Math.hypot(dx, dz) < outline.size : Math.max(dx, dz) < outline.size / 2;
};

type Picker = (point: ViewPoint) => Selectable | null;

const createPicker = (world: World, camera: THREE.Camera): Picker => {
  const byHandle = new Map(world.selectables.flatMap((s) => (s.handle ? [[s.handle, s] as const] : [])));
  // Fields have no sprite, and mines and yards have gaps in theirs: these also answer
  // to a click on the ground inside their outline.
  const plots = world.selectables.filter((s) => !isUnit(s));
  const units = new Set(world.selectables.filter(isUnit).map((s) => s.handle));
  const ray = new THREE.Raycaster();
  const ground = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  const onGround = new THREE.Vector3();
  const pointer = new THREE.Vector2();

  const spriteAt = (point: ViewPoint, accepts: (handle: SpriteHandle) => boolean): Selectable | null => {
    const handle = world.sprites.hit(camera, point, (h) => byHandle.has(h) && isStanding(h) && accepts(h));

    return handle ? (byHandle.get(handle) ?? null) : null;
  };

  const plotAt = (point: ViewPoint): Selectable | null => {
    ray.setFromCamera(pointer.set(point.x, point.y), camera);

    if (!ray.ray.intersectPlane(ground, onGround)) {
      return null;
    }

    return plots.find((s) => (s.handle === null || isStanding(s.handle)) && isInOutline(s, onGround)) ?? null;
  };

  return (point) => {
    const exact = spriteAt({ ...point, reach: 0 }, () => true);

    if (exact && isUnit(exact)) {
      return exact;
    }

    // Units are small: a near miss still means the unit, with less room over a building.
    const reach = exact ? point.reach / 2 : point.reach;

    return spriteAt({ ...point, reach }, (h) => units.has(h)) ?? exact ?? plotAt(point) ?? spriteAt(point, () => true);
  };
};

export const createSelection = ({ canvas, stage, root, camera, world, labels, wake }: SelectionParts): Selection => {
  const panel = createPanel(stage);
  const outline = createOutline(root);
  const pick = createPicker(world, camera);
  const barElement = el("wt3d-health", "");
  const cameraUp = new THREE.Vector3();
  let selected: Selectable | null = null;
  let hovered: Selectable | null = null;
  let live = false;
  /** Where the mouse is over the village, or null. */
  let mouse: ViewPoint | null = null;

  const bar = labels.add(barElement, {
    at: (out) => {
      if (!selected) {
        return;
      }

      cameraUp.setFromMatrixColumn(camera.matrixWorld, 1);
      out.set(selected.at.x, 0, selected.at.z).addScaledVector(cameraUp, selected.top);
    },
    align: [0.5, 1],
  });

  const pointOf = (event: PointerEvent | MouseEvent, reach: number): ViewPoint => {
    const box = canvas.getBoundingClientRect();

    return {
      x: ((event.clientX - box.left) / box.width) * 2 - 1,
      y: 1 - ((event.clientY - box.top) / box.height) * 2,
      reach,
      height: box.height,
    };
  };

  const hover = (next: Selectable | null): void => {
    if (next === hovered) {
      return;
    }

    hovered?.handle?.tint.setScalar(1);
    next?.handle?.tint.setScalar(HOVER_LIGHT);
    canvas.style.cursor = next ? "pointer" : "";
    hovered = next;
  };

  const select = (next: Selectable | null): void => {
    selected = next;

    if (!next) {
      panel.hide();
    }

    wake();
  };

  const onMove = (event: PointerEvent): void => {
    if (event.pointerType !== "mouse" || !live) {
      return;
    }

    mouse = pointOf(event, MOUSE_REACH);
    panel.preload();
  };

  const onLeave = (): void => {
    mouse = null;
  };

  // A click, not a press: a finger that scrolls the page never selects.
  const onClick = (event: MouseEvent): void => {
    if (!live) {
      return;
    }

    const isTouch = event instanceof PointerEvent && event.pointerType !== "mouse";

    select(pick(pointOf(event, isTouch ? TOUCH_REACH : MOUSE_REACH)));
  };

  const onKey = (event: KeyboardEvent): void => {
    if (event.key === "Escape" && selected) {
      select(null);
    }
  };

  canvas.addEventListener("pointermove", onMove, { passive: true });
  canvas.addEventListener("pointerleave", onLeave);
  canvas.addEventListener("click", onClick);
  window.addEventListener("keydown", onKey);

  const update = ({ time, live: isLive, needsHouses }: SelectionState): void => {
    live = isLive;

    // The new house is gone again when the reader scrolls back.
    if (selected && (!live || (selected.handle && !isStanding(selected.handle)))) {
      select(null);
    }

    // Villagers walk under a mouse at rest, so this looks again on every frame.
    hover(live && mouse ? pick(mouse) : null);
    outline.show(selected);
    bar.opacity = selected && OBJECTS[selected.kind].health > 0 ? 1 : 0;

    if (selected) {
      barElement.classList.toggle("is-nature", !selected.owned);
      panel.show({ selected, load: selected.load?.(time) ?? null, needsHouses });
    }
  };

  const dispose = (): void => {
    canvas.removeEventListener("pointermove", onMove);
    canvas.removeEventListener("pointerleave", onLeave);
    canvas.removeEventListener("click", onClick);
    window.removeEventListener("keydown", onKey);
    panel.dispose();
  };

  return { update, dispose };
};
