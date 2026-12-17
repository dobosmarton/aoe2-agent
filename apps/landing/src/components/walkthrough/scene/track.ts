import * as THREE from "three";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";

import { createBillboardBoxes } from "./boxes";
import { el, type Label, type Labels } from "./labels";
import { fatSegments, lineMaterial } from "./lines";

// Tracking, shown in the village: each tracked villager gets a box facing the camera,
// as the tracker draws it on the screen, with two fainter boxes where it stood on
// earlier frames, a trail of its recent positions and its track ID. The trail and the
// earlier boxes are what tracking adds over detection: the same ID across frames. The
// earlier boxes step from frame to frame; the trail grows and recedes evenly with the
// villager. IDs and trails are illustrative; no recorded run stores track histories.

const TRACK_COLOR = new THREE.Color(0.5, 0.95, 2.1);
/** Remembered positions per villager, newest first. */
const SAMPLES = 16;
/** Seconds between remembered positions, like frames arriving. */
const SAMPLE_EVERY = 0.2;
const BOX_W = 0.62;
const BOX_H = 1.0;
/** Earlier boxes as [samples ago, opacity], oldest first so the current box draws on top. */
const EARLIER_BOXES = [
  [8, 0.22],
  [4, 0.4],
] as const;
/** Small screens show the first few IDs only, so the crowd by the Town Center stays legible. */
const PHONE_TAGS = 5;
/** Height of a trail above the ground. */
const TRAIL_Y = 0.03;
/** Trail points when there is nothing to draw: one segment under the ground. */
const NO_TRAIL = [0, -10, 0, 0, -10, 0];

export type Tracked = { anchor: THREE.Vector3; walking: boolean };

export type Tracking = {
  group: THREE.Group;
  /** `on` fades the boxes, trails and IDs in; `time` in seconds paces the remembered positions. */
  update: (on: number, time: number) => void;
};

type TrackItem = {
  tracked: Tracked;
  history: THREE.Vector3[];
  geometry: LineSegmentsGeometry;
  /** The trail's segments, six numbers each, rewritten in place. */
  segments: THREE.InterleavedBuffer;
  label: Label;
  /** Time the last position was remembered. */
  last: number;
};

/** A trail geometry with room for one segment per remembered position, and its buffer. */
const createTrailGeometry = (): { geometry: LineSegmentsGeometry; segments: THREE.InterleavedBuffer } => {
  const geometry = new LineSegmentsGeometry();

  geometry.setPositions(new Float32Array(SAMPLES * 6));

  const start = geometry.getAttribute("instanceStart");

  if (!(start instanceof THREE.InterleavedBufferAttribute)) {
    throw new Error("Trail segments are not in an interleaved buffer");
  }

  start.data.setUsage(THREE.DynamicDrawUsage);

  return { geometry, segments: start.data };
};

// The trail runs from the villager itself through its remembered positions, and its
// oldest stretch shortens as the next position comes due (`due`, 0..1). Drawn between
// remembered positions only, it would jump a segment forward at each one.
const writeTrail = (item: TrackItem, due: number): void => {
  const { array } = item.segments;
  const { history } = item;
  let count = 0;

  const add = (ax: number, az: number, bx: number, bz: number): void => {
    if ((ax - bx) ** 2 + (az - bz) ** 2 < 1e-6) {
      return;
    }

    array.set([ax, TRAIL_Y, az, bx, TRAIL_Y, bz], count * 6);
    count++;
  };

  const head = item.tracked.anchor;
  const oldest = history[history.length - 1];
  const before = history[history.length - 2];

  add(head.x, head.z, history[0].x, history[0].z);

  for (let k = 0; k + 2 < history.length; k++) {
    add(history[k].x, history[k].z, history[k + 1].x, history[k + 1].z);
  }

  add(before.x, before.z, before.x + (oldest.x - before.x) * (1 - due), before.z + (oldest.z - before.z) * (1 - due));

  if (count === 0) {
    array.set(NO_TRAIL, 0);
    count = 1;
  }

  item.geometry.instanceCount = count;
  item.segments.needsUpdate = true;
};

export const createTracking = (tracked: readonly Tracked[], ids: readonly number[], labels: Labels): Tracking => {
  const group = new THREE.Group();

  group.name = "tracking";

  const boxes = createBillboardBoxes(tracked.length * 3, { line: 1.25, bracket: 2.6, fill: 0.05 });

  group.add(boxes.mesh);

  const trailMaterial = lineMaterial({ color: TRACK_COLOR, width: 2.25, opacity: 0 });

  const items = tracked.map((villager, i): TrackItem => {
    const history = Array.from({ length: SAMPLES }, () => villager.anchor.clone());
    const { geometry, segments } = createTrailGeometry();
    const trail = fatSegments([0, 0, 0, 0, 0, 0], trailMaterial);

    trail.geometry.dispose();
    trail.geometry = geometry;
    group.add(trail);

    const label = labels.add(el(`wt3d-tag${i >= PHONE_TAGS ? " is-minor" : ""}`, `track_${ids[i % ids.length]}`), {
      at: (out) => out.copy(villager.anchor).setY(villager.anchor.y + BOX_H + 0.05),
      offset: [0, -4],
      align: [0.5, 1],
    });

    return { tracked: villager, history, geometry, segments, label, last: -1 };
  });

  const centre = new THREE.Vector3();
  const faint = TRACK_COLOR.clone();

  const update = (on: number, time: number): void => {
    group.visible = on > 0.005;
    trailMaterial.opacity = on * 0.85;
    boxes.begin();

    for (const item of items) {
      const { anchor, walking } = item.tracked;

      if (time - item.last >= SAMPLE_EVERY) {
        // Keep the beat when a frame runs a little late, so the trail's tail never waits.
        item.last = time - item.last < 2 * SAMPLE_EVERY ? item.last + SAMPLE_EVERY : time;
        item.history.pop();
        item.history.unshift(anchor.clone());
      }

      item.label.opacity = on;

      if (!group.visible) {
        continue;
      }

      writeTrail(item, THREE.MathUtils.clamp((time - item.last) / SAMPLE_EVERY, 0, 1));

      for (const [samplesAgo, alpha] of EARLIER_BOXES) {
        const p = item.history[samplesAgo];

        if (!walking || p.distanceToSquared(anchor) < 0.01) {
          continue;
        }

        centre.set(p.x, BOX_H / 2, p.z);
        boxes.set(centre, BOX_W, BOX_H, faint, on * alpha);
      }

      centre.copy(anchor).setY(BOX_H / 2);
      boxes.set(centre, BOX_W, BOX_H, TRACK_COLOR, on);
    }

    boxes.end();
  };

  return { group, update };
};
