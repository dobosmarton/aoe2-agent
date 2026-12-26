import selection from "../selection-data.json";
import type { SpriteHandle } from "./sprites";

// What a visitor can select in the village, with the values the game shows for it
// (scripts/build_walkthrough_panel.py).

export type ObjectKind = keyof typeof selection.objects;

export type Stat = { icon: string; value: string };

export type Command = {
  icon: string;
  /** Column and row in the 5 x 3 button grid, from 0. */
  column: number;
  row: number;
  /** "red": the resources are missing; "dark": not available now. */
  state?: string;
};

export type ObjectData = { name: string; icon: string; health: number; stats: Stat[]; commands: Command[] };

export type Selectable = {
  kind: ObjectKind;
  /** The player's own, as opposed to nature's. */
  owned: boolean;
  /** Where it stands: a sprite's anchor (which moves with it) or the centre of a field. */
  at: { x: number; z: number };
  /** The outline on the ground: a circle of this radius, or a square with this edge (tiles). */
  outline: { shape: "circle" | "square"; size: number };
  /** Height of the health bar over the ground, as drawn on screen (tiles). */
  top: number;
  /** Null for a field, which is part of the ground. */
  handle: SpriteHandle | null;
  /** What a villager carries at this scene time. */
  load?: (time: number) => { icon: string; amount: number };
};

export const OBJECTS: Record<ObjectKind, ObjectData> = selection.objects;

export const NEEDS_HOUSES = selection.needsHouses;

/** The icon sheet: square cells, filled row by row. */
export const ICONS: { columns: number; rows: number; cells: Record<string, number> } = selection.icons;
