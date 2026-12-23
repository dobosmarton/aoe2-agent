// Category colours of apps/agent/src/overlay.py, lifted in lightness so they glow on
// the dark stage. Shared by the scene and the detector figure on the home page.
const UNIT_COLOR = "#ff4f6a";
const CATEGORY_COLOR = new Map<string, string>([
  ["resource", "#3fd27a"],
  ["animal", "#ffae42"],
  ["building", "#5b8dff"],
  ["defense", "#b36bff"],
  ["unit", UNIT_COLOR],
]);

/** A detection category's colour; an unknown category draws as a unit. */
export const categoryColor = (category: string): string => CATEGORY_COLOR.get(category) ?? UNIT_COLOR;
