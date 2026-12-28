// Copy for the home page walkthrough: one real turn from a recorded game, in seven
// chapters. Facts follow docs/agent/*.md; numbers about the frame come from
// turn-data.json (scripts/build_walkthrough_data.py). Bodies are trusted HTML written
// here, rendered with set:html so inline <code> works.

import turn from "./turn-data.json";

export type Chapter = {
  /** Anchor id, also used by the rail. */
  id: string;
  /** Short name for the rail. */
  name: string;
  title: string;
  body: string;
  /** Docs page that covers the chapter, as `<section>/<page>` plus an optional hash. */
  doc: { slug: string; hash?: string; label: string };
  /** Scroll length of the chapter, in viewport heights. */
  length: number;
};

export type Role = { role: string; model: string };

/** A line on the Perception plate that rules an action out. */
export type Fact = "entities" | "population" | "idle";

export type CatalogEntry = {
  id: string;
  /** The reading that allows or rules it out. */
  why: string;
} & (
  | {
      /** The plate's line that rules it out. */
      ruledOutBy: Fact;
    }
  | {
      /** The policy's probability for it. */
      score: number;
    }
);

export type InputStep = { key: string; does: string };

const classCounts: Record<string, number> = turn.classes;
const count = (cls: string): number => classCounts[cls] ?? 0;
const hud = turn.hud.readings;

export const TURN_FACTS = {
  /** The recorder numbers its frames at the end of their names. */
  captureId: Number(turn.frame.run.split("_").pop()) || 1,
  frameSize: `${turn.frame.width} × ${turn.frame.height}`,
  boxes: turn.entities.length,
  villagers: count("villager"),
  trees: count("tree"),
  farms: count("farm"),
  houses: count("house"),
  hud,
};

/** The catalog action the policy picks on this frame. */
export const PICKED_ACTION = "build_house";

/** The input the picked action becomes, in the order the actor sends it. */
export const ACTION_INPUT: readonly InputStep[] = [
  { key: "q", does: "build menu" },
  { key: "q", does: "house" },
  { key: "hover", does: "find ground" },
  { key: "click", does: "place" },
  { key: "h", does: "Town Center" },
];

/**
 * The policy's real answer for this frame: jev-1.14.0, asked once on 2026-12-26 through
 * the agent's own request builder, with the frame's readings and the two illustrative
 * strategist goals. `limit` is AOE2_POLICY_MIN_CONFIDENCE and `catalogSize` the catalog,
 * both as they were on that day.
 */
export const POLICY_ANSWER = { confidence: 0.94, limit: 0.65, possible: 11, catalogSize: 98 };

export const CHAPTERS: Chapter[] = [
  {
    id: "capture",
    name: "Capture",
    title: "Grab the window",
    body: `The perceive loop captures the game window every 0.1 s, with <code>mss</code> in the Windows VM or ScreenCaptureKit on macOS. Detection, OCR and camera analysis all read the same bytes.`,
    doc: { slug: "agent/perception", label: "Perception" },
    length: 0.8,
  },
  {
    id: "detect",
    name: "Detect",
    title: "Find every entity",
    body: `A YOLO26n model trained on 65 classes boxes the units, buildings, animals and resources. On this frame it returns ${TURN_FACTS.boxes} boxes: ${TURN_FACTS.villagers} villagers, ${TURN_FACTS.trees} trees, ${TURN_FACTS.farms} farms, ${TURN_FACTS.houses} houses and the rest. A tracker then gives each box an ID that stays the same from frame to frame.`,
    doc: { slug: "detection/detector", label: "Entity detector" },
    length: 2.2,
  },
  {
    id: "hud",
    name: "Read the HUD",
    title: "Read the resource bar",
    body: `Template matching reads the resource bar on the machine itself; no image goes to the models that decide. This frame: ${hud.wood} wood, ${hud.food} food, ${hud.gold} gold, ${hud.stone} stone, population ${hud.population}, ${hud.age}.`,
    doc: { slug: "agent/perception", hash: "hud-reading", label: "HUD reading" },
    length: 1.3,
  },
  {
    id: "publish",
    name: "Publish",
    title: "Publish one frozen frame",
    body: `Boxes, track IDs and HUD readings become one immutable <code>Perception</code>, stamped with capture IDs and the ledger's revisions. The <code>FramePipe</code> hands it to the act and deliberate loops. From here on, every role reads text.`,
    doc: { slug: "agent/perception", hash: "the-published-frame", label: "The published frame" },
    length: 0.8,
  },
  {
    id: "decide",
    name: "Decide",
    title: "Pick one action",
    body: `Population is at its cap and no villager is idle, so <code>queue_villager</code> and the <code>assign_*</code> actions drop out of the ${POLICY_ANSWER.catalogSize}-action catalog. The TypeSafe policy scores the ${POLICY_ANSWER.possible} that are left and picks <code>build_house</code>; when it is late or unsure, the agent's own needs decide. The strategist only sets goals, and the executor LLM sleeps until the agent is stuck.`,
    doc: { slug: "agent/decision-loops", label: "Decision loops" },
    length: 2.5,
  },
  {
    id: "act",
    name: "Act",
    title: "Place the house",
    body: `Under the input lock the actor checks the choice against the newest frame, selects a builder and presses <kbd>q</kbd> <kbd>q</kbd>. With the house on the cursor it hovers candidate spots and reads the game's own placement preview, which turns red where the ground is taken. It clicks the first clear spot and presses <kbd>h</kbd>.`,
    doc: { slug: "agent/actions-and-execution", hash: "building-placement", label: "Building placement" },
    length: 2.55,
  },
  {
    id: "verify",
    name: "Verify",
    title: "Check the result",
    body: `The action ledger records the order as pending. When 25 wood leaves the HUD it is purchased; when the population cap rises by 5 it is confirmed. A new frame is already on its way, and the loop starts again.`,
    doc: { slug: "agent/actions-and-execution", hash: "action-ledger-and-reconciliation", label: "Action ledger" },
    length: 1.5,
  },
];

/** Roles shown in the Decide chapter (docs/agent/overview.md, "Roles"). */
export const ROLES = {
  policy: { role: "TypeSafe policy", model: "jev-1.14.0" },
  strategist: { role: "Strategist", model: "gpt-6.1-terra" },
  executor: { role: "Executor", model: "gpt-6-luna" },
} satisfies Record<string, Role>;

/** Catalog entries shown in the Decide chapter: four this frame rules out, and the policy's top three with `wait`. */
export const CATALOG: CatalogEntry[] = [
  { id: "queue_villager", why: `population ${hud.population}`, ruledOutBy: "population" },
  { id: PICKED_ACTION, why: "25 wood", score: 0.95 },
  { id: "assign_wood", why: "no idle villager", ruledOutBy: "idle" },
  { id: "build_blacksmith", why: "150 wood", score: 0.03 },
  { id: "advance_to_castle", why: "0 of 2 buildings", ruledOutBy: "entities" },
  { id: "build_barracks", why: "175 wood", score: 0.01 },
  { id: "tactical_handoff", why: "no army in view", ruledOutBy: "entities" },
  { id: "wait", why: "always", score: 0 },
];
