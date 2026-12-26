import * as THREE from "three";

import { CATALOG, type CatalogEntry, type Fact, PICKED_ACTION, POLICY_ANSWER, ROLES } from "../chapters";
import { easeOutCubic } from "./easing";
import { childOf, el, type Label, type Labels } from "./labels";
import type { GroundPoint, Layout } from "./layout";
import { CLOSE_RANKS_FROM, linkStrength, ruledOut } from "./ruling";
import type { SpriteHandle, SpriteLayer } from "./sprites";
import type { SceneState } from "./timeline";
import { createVision } from "./vision";

// Decide: from the frame to one action, in the village it is about. The policy imagines
// every listed action where it would happen (vision.ts). Lines from the plate's readings
// rule actions out, the probability gathers in the ones that are left, and build_house gets
// nearly all of it. In Act that imagined house is the one on the cursor.

const RULED_OUT_LINK = "rgb(255 122 144 / 0.85)";
/** A chip floats this far over its picture, tiles. */
const CHIP_GAP = 0.5;
/** The imagined picture itself, behind its points, and once it is certain. */
const PICTURE_ALPHA = 0.5;
const PICTURE_TINT = new THREE.Color(0.45, 1.0, 2.2);
const CERTAIN_ALPHA = 0.88;
const CERTAIN_TINT = new THREE.Color(0.75, 1.15, 1.9);
/** Left out on small screens. */
const MINOR = ["assign_wood", "tactical_handoff", "wait"];
/** The confidence stands this far to the left of the picked picture, tiles. */
const READING_ASIDE = 1.9;
/** Soldiers of the imagined army, from its middle, tiles. */
const ARMY = [
  { x: -0.7, z: 0.5 },
  { x: 0.5, z: -0.7 },
  { x: 0.7, z: 0.7 },
];

/** What an action would look like: a sprite, or a few of them, and where. */
type Site = GroundPoint & { sprite: string; group?: readonly GroundPoint[] };

export type Village = Pick<SpriteLayer, "add" | "heightOf" | "pointsOf">;

type DecideParts = {
  labels: Labels;
  layout: Layout;
  sprites: Village;
  /** The published plate (publish.ts) and its size. */
  plate: THREE.Object3D;
  plateSize: THREE.Vector2;
  /** Writes the plate's line for `fact` in world coordinates. */
  factAt: (fact: Fact, out: THREE.Vector3) => THREE.Vector3;
  small: boolean;
};

export type Decide = {
  points: THREE.Points;
  /** `light`: the village's light, 0..1; `halfPixels`: half the view's height in device px. */
  update: (state: SceneState, time: number, light: number, halfPixels: number) => void;
};

type Option = {
  label: Label;
  element: HTMLElement;
  value: HTMLElement;
  why: string;
  /** The policy's probability; null for an action the frame rules out. */
  score: number | null;
  picked: boolean;
  foot: THREE.Vector3;
  site: Site;
  pictures: SpriteHandle[];
  /** Place in the list, and among the ruled-out actions. */
  index: number;
  rank: number;
  shown: string;
};

const isPossible = (entry: CatalogEntry): entry is Extract<CatalogEntry, { score: number }> => "score" in entry;

const createSites = ({ tc, toGround, cursorStart, W, H }: Layout): Record<string, Site> => {
  const at = (x: number, y: number, sprite: string): Site => ({ ...toGround(x * W, y * H), sprite });

  return {
    queue_villager: at(0.399, 0.727, "vilm_walk_d2"),
    assign_wood: at(0.68, 0.727, "vilm_chop_d2"),
    [PICKED_ACTION]: { ...cursorStart, sprite: "house_0" },
    build_blacksmith: at(0.762, 0.55, "blacksmith"),
    build_barracks: at(0.278, 0.573, "barracks"),
    advance_to_castle: { x: tc.x, z: tc.z, sprite: "castle_age" },
    tactical_handoff: { ...at(0.756, 0.394, "militia_d2"), group: ARMY },
    wait: at(0.253, 0.67, "vilm_walk_d4"),
  };
};

const setText = (option: Option, text: string): void => {
  if (text === option.shown) {
    return;
  }

  option.value.textContent = text;
  option.label.size = null;
  option.shown = text;
};

/** The catalog as dots under the policy's name: they go dark as actions are ruled out. */
const catalogDots = (): string => {
  const stride = 37;

  return Array.from({ length: POLICY_ANSWER.catalogSize }, (_, i) => {
    const place = (i * stride) % POLICY_ANSWER.catalogSize;
    const kind = place === 0 ? "is-pick" : place < POLICY_ANSWER.possible ? "is-left" : "";

    return `<i class="${kind}" style="--at:${(place / POLICY_ANSWER.catalogSize).toFixed(3)}"></i>`;
  }).join("");
};

export const createDecide = ({ labels, layout, sprites, plate, plateSize, factAt, small }: DecideParts): Decide => {
  const sites = createSites(layout);

  const createOption = (entry: CatalogEntry, index: number): Option => {
    const site = sites[entry.id];
    const possible = isPossible(entry);
    const picked = entry.id === PICKED_ACTION;
    const minor = MINOR.includes(entry.id);
    const element = el(
      `wt3d-action${picked ? " is-pick" : ""}${possible ? " is-possible" : ""}${minor ? " is-minor" : ""}`,
      `<code>${entry.id}</code><span>${entry.why}</span>`,
    );
    const foot = new THREE.Vector3(site.x, 0, site.z);
    const top = sprites.heightOf(site.sprite) + CHIP_GAP;

    return {
      label: labels.add(element, {
        // Up in the picture is up on the screen.
        at: (out) => out.copy(foot).setY(top),
        align: [0.5, 1],
        keepInView: 6,
        leader: !possible,
        leaderColor: RULED_OUT_LINK,
        leaderMinor: true,
        leaderFrom: possible ? undefined : (out) => factAt(entry.ruledOutBy, out),
      }),
      element,
      value: childOf(element, "span"),
      why: entry.why,
      score: possible ? entry.score : null,
      picked,
      foot,
      site,
      pictures: (site.group ?? [{ x: 0, z: 0 }]).map(({ x, z }) => sprites.add(site.sprite, site.x + x, 0, site.z + z)),
      index,
      rank: CATALOG.slice(0, index).filter((other) => !isPossible(other)).length,
      shown: entry.why,
    };
  };

  const options = CATALOG.map(createOption);
  const vision = createVision({
    ideas: options.map(({ site, foot, score }) => ({ picture: sprites.pointsOf(site.sprite, site.group), foot, share: score })),
    plate,
    plateSize,
    small,
  });

  /** A point on the plate, -1..1 from its middle. */
  const onPlate = (x: number, y: number) => (out: THREE.Vector3) => {
    plate.localToWorld(out.set((x * plateSize.x) / 2, (y * plateSize.y) / 2, 0));
  };

  const policyElement = el(
    "wt3d-role",
    `<p class="wt3d-role-name">${ROLES.policy.role} <span class="wt3d-role-model">${ROLES.policy.model}</span></p><div class="wt3d-dots">${catalogDots()}</div><p class="wt3d-role-count"></p>`,
  );
  const policyCount = childOf(policyElement, ".wt3d-role-count");
  const policy = labels.add(policyElement, { at: onPlate(1, 1), offset: [20, 0], align: [0, 0], keepInView: 8 });

  // The two LLMs are not part of this turn: the strategist's goal feeds the policy, the
  // executor sleeps.
  const roles = labels.add(
    el(
      "wt3d-status is-goal is-minor",
      `<p>${ROLES.strategist.role} <i>${ROLES.strategist.model} · every 25 s</i></p><p>Goal: keep housing ahead of population</p><p class="is-asleep">${ROLES.executor.role} <i>${ROLES.executor.model} · asleep, no alarm</i></p>`,
    ),
    { at: onPlate(1, -1), offset: [20, 0], align: [0, 1], keepInView: 8 },
  );

  const { cursorStart } = layout;
  const reading = labels.add(
    el(
      "wt3d-reading",
      `<b>${POLICY_ANSWER.confidence}</b><span>confidence</span><div class="wt3d-gauge" style="--value:${POLICY_ANSWER.confidence};--limit:${POLICY_ANSWER.limit}"></div><span class="wt3d-limit">limit ${POLICY_ANSWER.limit}</span>`,
    ),
    { at: (out) => out.set(cursorStart.x - READING_ASIDE, 0, cursorStart.z + READING_ASIDE), align: [1, 0.3], keepInView: 8 },
  );

  const updatePictures = (option: Option, alpha: number, certain: number, light: number): void => {
    for (const picture of option.pictures) {
      picture.visible = alpha > 0.002;
      picture.alpha = alpha * THREE.MathUtils.lerp(PICTURE_ALPHA, CERTAIN_ALPHA, certain);
      // As bright in a dark village as in a lit one.
      picture.tint.lerpColors(PICTURE_TINT, CERTAIN_TINT, certain).multiplyScalar(1 / light);
    }
  };

  /** Moves an option on; returns how far it is ruled out. */
  const updateOption = (option: Option, state: SceneState, light: number): number => {
    const { on, gather, catalog, filter, score, pick } = state.decide;
    const appear = easeOutCubic(catalog * 2.2 - option.index * 0.15);
    const formed = on * THREE.MathUtils.smoothstep(gather, 0.5, 1);

    if (option.score === null) {
      const out = ruledOut(filter, option.rank);
      const gone = THREE.MathUtils.smoothstep(filter, CLOSE_RANKS_FROM, 1);

      option.label.opacity = on * appear * (1 - 0.35 * out) * (1 - gone);
      option.label.leaderOpacity = linkStrength(filter, option.rank);
      option.element.classList.toggle("is-filtered", out > 0.4);
      updatePictures(option, formed * (1 - out), 0, light);

      return out;
    }

    const counted = option.score * easeOutCubic((score - 0.2) / 0.8);
    const others = option.picked ? 1 : 1 - pick;
    const passed = option.picked && state.action.checked > 0.5;
    // A weak idea keeps only a trace of its picture.
    const strength = option.picked ? 1 : THREE.MathUtils.lerp(1, 0.2, THREE.MathUtils.smoothstep(score, 0.2, 1));

    option.label.shift[1] = (1 - appear) * 10;
    option.label.opacity = on * appear * others;
    option.element.classList.toggle("is-scored", score > 0.01);
    option.element.classList.toggle("is-chosen", option.picked && pick > 0.3);
    option.element.classList.toggle("is-checked", passed);
    option.element.style.setProperty("--wt-p", counted.toFixed(3));
    updatePictures(option, formed * strength * others, option.picked ? pick : 0, light);

    if (passed) {
      setText(option, "checked ✓");
    } else {
      setText(option, score > 0.01 ? counted.toFixed(2) : option.why);
    }

    return 0;
  };

  const update: Decide["update"] = (state, time, light, halfPixels) => {
    const { on, gather, catalog, filter, pick } = state.decide;
    // The texts beside the plate go with it.
    const texts = on * state.card.on;

    vision.update(state.decide, options.map((option) => updateOption(option, state, light)), time, halfPixels);

    policy.opacity = texts * THREE.MathUtils.smoothstep(gather, 0, 0.5);
    roles.opacity = texts * THREE.MathUtils.smoothstep(catalog, 0.3, 1);
    reading.opacity = texts * pick;
    policyElement.style.setProperty("--filter", (filter / CLOSE_RANKS_FROM).toFixed(3));
    policyElement.style.setProperty("--pick", pick.toFixed(3));

    const counted = filter > CLOSE_RANKS_FROM ? `${POLICY_ANSWER.possible} of ${POLICY_ANSWER.catalogSize} actions possible` : `${POLICY_ANSWER.catalogSize} actions`;

    if (policyCount.textContent !== counted) {
      policyCount.textContent = counted;
      policy.size = null;
    }
  };

  return { points: vision.points, update };
};
