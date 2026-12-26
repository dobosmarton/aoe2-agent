import * as THREE from "three";

import { fatSegments, lineMaterial, loop } from "./lines";
import type { Selectable } from "./selectable";

// The game's white outline on the ground under a selected object: a circle for units,
// trees and mines, a tile square for buildings and fields.

const SEGMENTS = 40;
/** Just over the fields, and drawn before the sprites, which cover its far side. */
const OUTLINE_Y = 0.03;
const OUTLINE_ORDER = 0.5;

/** What an outline is drawn for: its ground point, which can move, and its shape. */
type Outlined = Pick<Selectable, "at" | "outline">;

export type Outline = { show: (outlined: Outlined | null) => void };

export const createOutline = (root: THREE.Object3D): Outline => {
  const material = lineMaterial({ color: "#ffffff", width: 2 });
  const circle = Array.from({ length: SEGMENTS }, (_, k) => {
    const a = (k / SEGMENTS) * Math.PI * 2;

    return new THREE.Vector3(Math.cos(a), 0, Math.sin(a));
  });
  const square = [
    [-0.5, -0.5],
    [0.5, -0.5],
    [0.5, 0.5],
    [-0.5, 0.5],
  ].map(([x, z]) => new THREE.Vector3(x, 0, z));
  const shapes = { circle: fatSegments(loop(circle), material), square: fatSegments(loop(square), material) };

  for (const shape of Object.values(shapes)) {
    shape.visible = false;
    shape.renderOrder = OUTLINE_ORDER;
    root.add(shape);
  }

  const show = (outlined: Outlined | null): void => {
    shapes.circle.visible = outlined?.outline.shape === "circle";
    shapes.square.visible = outlined?.outline.shape === "square";

    if (!outlined) {
      return;
    }

    const shape = shapes[outlined.outline.shape];

    shape.position.set(outlined.at.x, OUTLINE_Y, outlined.at.z);
    shape.scale.setScalar(outlined.outline.size);
  };

  return { show };
};
