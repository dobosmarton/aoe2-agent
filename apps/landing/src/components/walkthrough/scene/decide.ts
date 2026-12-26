import * as THREE from "three";

import { CATALOG, type CatalogEntry, type Fact, PICKED_ACTION, POLICY_ANSWER, ROLES } from "../chapters";
import { createDial, dialAngle } from "./dial";
import { easeInOutCubic, easeOutCubic } from "./easing";
import { childOf, el, type Label, type Labels } from "./labels";
import { PLATE_H, PLATE_W } from "./publish";
import { CLOSE_RANKS_FROM, linkStrength, ruledOut } from "./ruling";
import type { SceneState } from "./timeline";

// Decide: from the frame to one action. The Perception plate docks; lines from its
// readings rule catalog actions out; the ones left close ranks and the policy scores them; the dial shows how sure it is. The picked tile then turns into
// the game (portal.ts).

// Where the parts stand, in the decision's local coordinates: the plate, the catalog
// hanging from its lower left corner, and the dial to the right of both.
export const DECIDE_PLATE = new THREE.Vector3(-3.2, 2.2, 0);
const DECIDE_CATALOG = new THREE.Vector3(DECIDE_PLATE.x - PLATE_W / 2, DECIDE_PLATE.y - PLATE_H / 2, 0);
const DIAL = new THREE.Vector3(4.7, 0.5, 0);
const DIAL_SCALE = 2.1;

const RULED_OUT_LINK = "rgb(255 122 144 / 0.85)";
const PICK_LINK = "rgb(124 196 255 / 0.95)";
const GOAL_LINK = "rgb(255 209 102 / 0.8)";
/** A row's height plus the gap below it, as a share of its height. */
const ROW_PITCH = 1.18;
/** From the plate to the catalog's title, CSS px. The first row hangs one row pitch below that. */
const TITLE_DROP = 8;
/** Used until a row has been measured. */
const DEFAULT_ROW_HEIGHT = 28;

type Anchors = {
  toWorld: (local: THREE.Vector3) => THREE.Vector3;
  /** Writes the plate's line for `fact` in world coordinates. */
  factAt: (fact: Fact, out: THREE.Vector3) => THREE.Vector3;
  /** What the camera looks at, in world coordinates: the middle of the free part of the view. */
  focus: THREE.Vector3;
};

export type Decide = {
  /** The dial, in the decision's local coordinates. */
  group: THREE.Group;
  update: (state: SceneState, time: number) => void;
  /** The picked action's tile. */
  tile: Label;
};

type Row = {
  label: Label;
  element: HTMLElement;
  value: HTMLElement;
  why: string;
  score: number | null;
  picked: boolean;
  /** Place in the full list, and among the rows of its own kind (possible or ruled out). */
  index: number;
  rank: number;
  shown: string;
};

const isPossible = (entry: CatalogEntry): entry is Extract<CatalogEntry, { score: number }> => "score" in entry;

const setText = (row: Row, text: string): void => {
  if (text === row.shown) {
    return;
  }

  row.value.textContent = text;
  row.shown = text;
};

export const createDecide = (labels: Labels, { toWorld, factAt, focus }: Anchors): Decide => {
  const group = new THREE.Group();
  const dial = createDial();

  dial.group.position.copy(DIAL);
  dial.group.scale.setScalar(DIAL_SCALE);
  group.add(dial.group);

  // How far the picked tile has left its row for the middle of the view.
  let away = 0;

  const toWorldInto = (local: THREE.Vector3, out: THREE.Vector3): void => {
    out.copy(toWorld(local));
  };

  /** Writes a point given in dial radii from the dial's centre. */
  const dialPoint = (x: number, y: number, out: THREE.Vector3): void =>
    toWorldInto(out.set(x, y, 0).multiplyScalar(DIAL_SCALE).add(DIAL), out);

  const rowAt = (picked: boolean, out: THREE.Vector3): void => {
    toWorldInto(DECIDE_CATALOG, out);

    if (picked && away > 0) {
      out.lerp(focus, away);
    }
  };

  const createRow = (entry: CatalogEntry, index: number): Row => {
    const possible = isPossible(entry);
    const picked = entry.id === PICKED_ACTION;
    const element = el(`wt3d-action${picked ? " is-pick" : ""}`, `<code>${entry.id}</code><span>${entry.why}</span>`);
    const label = labels.add(element, {
      at: (out) => rowAt(picked, out),
      align: [0, 0],
      leader: true,
      leaderColor: possible ? PICK_LINK : RULED_OUT_LINK,
      // The rows are as wide as the plate there, so its links would run across them.
      leaderMinor: !possible,
      leaderFrom: (out) => (possible ? dialPoint(-1, 0, out) : factAt(entry.ruledOutBy, out)),
    });

    label.leaderOpacity = 0;

    return {
      label,
      element,
      value: childOf(element, "span"),
      why: entry.why,
      score: possible ? entry.score : null,
      picked,
      index,
      rank: CATALOG.slice(0, index).filter((other) => isPossible(other) === possible).length,
      shown: entry.why,
    };
  };

  const rows = CATALOG.map(createRow);
  const tile = rows[CATALOG.findIndex((entry) => entry.id === PICKED_ACTION)].label;

  const titleElement = el("wt3d-catalog-title", `<span>${POLICY_ANSWER.catalogSize} actions</span>`);
  const titleText = childOf(titleElement, "span");
  const title = labels.add(titleElement, { at: (out) => rowAt(false, out), offset: [0, TITLE_DROP], align: [0, 0] });

  const policy = labels.add(
    el("wt3d-role", `<p class="wt3d-role-name">${ROLES.policy.role}</p><p class="wt3d-role-model">${ROLES.policy.model}</p>`),
    { at: (out) => dialPoint(0, 1.3, out), offset: [0, -4], align: [0.5, 1], keepInView: 4 },
  );

  const readingElement = el("wt3d-reading", `<b>0.00</b><span>confidence</span>`);
  const readingValue = childOf(readingElement, "b");
  const reading = labels.add(readingElement, { at: (out) => dialPoint(0, 0, out) });

  const limitAngle = dialAngle(POLICY_ANSWER.limit);
  const limit = labels.add(el("wt3d-limit is-minor", `limit ${POLICY_ANSWER.limit}`), {
    at: (out) => dialPoint(Math.cos(limitAngle) * 1.34, Math.sin(limitAngle) * 1.34, out),
    align: [1, 0],
  });

  // The two LLMs are not part of this turn: the strategist's goal feeds the policy, the
  // executor sleeps.
  const strategist = labels.add(
    el(
      "wt3d-status is-goal is-minor",
      `<p>${ROLES.strategist.role} <i>${ROLES.strategist.model} · every 25 s</i></p><p>Goal: keep housing ahead of population</p>`,
    ),
    {
      at: (out) => dialPoint(0, -1.3, out),
      offset: [0, 26],
      align: [0.5, 0],
      leader: true,
      leaderColor: GOAL_LINK,
      leaderMinor: true,
      keepInView: 8,
    },
  );
  const executor = labels.add(
    el("wt3d-status is-asleep is-minor", `<p>${ROLES.executor.role} <i>${ROLES.executor.model} · asleep, no alarm</i></p>`),
    { at: (out) => dialPoint(0, -1.3, out), offset: [0, 92], align: [0.5, 0], keepInView: 8 },
  );

  const updateRow = (row: Row, state: SceneState, pitch: number): void => {
    const { catalog, filter, score, pick } = state.decide;
    const { on: left, checked, entered, open } = state.action;
    const appear = easeOutCubic(catalog * 2.2 - row.index * 0.15);
    const closed = easeInOutCubic((filter - CLOSE_RANKS_FROM) / (1 - CLOSE_RANKS_FROM));
    // The rest of the decision steps back once the tile is on its way.
    const rest = 1 - left;

    row.label.shift[0] = (1 - appear) * -16;

    if (row.score === null) {
      const out = ruledOut(filter, row.rank);

      row.label.opacity = appear * (1 - 0.45 * out) * (1 - closed) * rest;
      row.label.leaderOpacity = linkStrength(filter, row.rank);
      row.label.shift[0] += easeOutCubic(out) * 14;
      row.label.shift[1] = TITLE_DROP + (row.index + 0.8) * pitch;
      row.element.classList.toggle("is-filtered", out > 0.4);

      return;
    }

    const place = THREE.MathUtils.lerp(row.index, row.rank, closed);
    const scored = easeOutCubic(score * 1.3 - row.rank * 0.1);

    row.label.shift[1] = TITLE_DROP + (place + 0.8) * pitch;
    row.label.opacity = appear * (row.picked ? 1 - THREE.MathUtils.smoothstep(open, 0, 0.3) : (1 - 0.6 * pick) * rest);
    row.label.leaderOpacity = row.picked ? pick * rest : 0;

    row.element.classList.toggle("is-chosen", row.picked && pick > 0.3);

    // The actor's check, before any input: still possible on the newest frame.
    const passed = row.picked && checked > 0.5;

    row.element.classList.toggle("is-checked", passed);
    // From here the portal draws the tile's face and edge; only the text stays.
    row.element.classList.toggle("is-open", row.picked && entered > 0.5);
    row.element.style.setProperty("--wt-p", passed ? "1" : (row.score * scored).toFixed(3));

    if (passed) {
      setText(row, "checked ✓");
    } else {
      setText(row, score > 0.01 ? (row.score * scored).toFixed(2) : row.why);
    }

    if (row.picked) {
      // It hangs from the plate by its corner and waits in the middle of the view by its own.
      row.label.shift[1] *= rest;
      row.label.options.align = [left / 2, left / 2];
    }
  };

  const update = (state: SceneState, time: number): void => {
    const { on, catalog, filter, score, pick } = state.decide;
    const rest = 1 - state.action.on;
    const pitch = (rows[0].label.size?.[1] ?? DEFAULT_ROW_HEIGHT) * ROW_PITCH;

    away = state.action.on;
    dial.update({ on: on * rest, score, pick }, time);

    for (const row of rows) {
      updateRow(row, state, pitch);
    }

    title.opacity = THREE.MathUtils.clamp(catalog * 3, 0, 1) * rest;

    const heading = filter > CLOSE_RANKS_FROM ? `${POLICY_ANSWER.possible} of ${POLICY_ANSWER.catalogSize} possible` : `${POLICY_ANSWER.catalogSize} actions`;

    if (titleText.textContent !== heading) {
      titleText.textContent = heading;
    }

    policy.opacity = on * rest;
    strategist.opacity = THREE.MathUtils.smoothstep(catalog, 0.3, 1) * rest;
    executor.opacity = THREE.MathUtils.smoothstep(catalog, 0.6, 1) * 0.6 * rest;

    const confidence = (POLICY_ANSWER.confidence * score).toFixed(2);

    reading.opacity = Math.min(1, score * 5) * rest;
    limit.opacity = THREE.MathUtils.smoothstep(score, 0, 0.3) * rest;

    if (readingValue.textContent !== confidence) {
      readingValue.textContent = confidence;
    }
  };

  return { group, update, tile };
};
