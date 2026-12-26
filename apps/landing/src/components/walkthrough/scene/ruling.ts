import * as THREE from "three";

import { fadeWindow } from "./easing";

// Decide: when each reading on the Perception plate (publish.ts) rules out its catalog
// action (decide.ts), in units of the timeline's `filter`, 0..1.

/** Each ruled-out row leaves this much later than the one before, and takes this long. */
const STAGGER = 0.17;
const LENGTH = 0.2;

/** From here the ruled-out actions leave the village, up to `filter` 1. */
export const CLOSE_RANKS_FROM = 0.78;

/** How far the ruled-out row `rank` is on its way out, 0..1. */
export const ruledOut = (filter: number, rank: number): number => THREE.MathUtils.clamp((filter - rank * STAGGER) / LENGTH, 0, 1);

/** How strongly the link from the plate to the ruled-out row `rank` shows, 0..1. */
export const linkStrength = (filter: number, rank: number): number =>
  fadeWindow(filter, rank * STAGGER, rank * STAGGER + 0.06, CLOSE_RANKS_FROM, CLOSE_RANKS_FROM + 0.12);
