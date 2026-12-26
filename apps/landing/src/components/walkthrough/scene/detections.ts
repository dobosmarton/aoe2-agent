import * as THREE from "three";

import { categoryColor } from "../categories";
import { createBoxes, LAND_DELAY_SPAN, LAND_DURATION } from "./boxes";
import type { GroundPoint, Layout } from "./layout";
import type { SceneState } from "./timeline";
import type { TurnData, TurnEntity } from "./types";
import type { Worker } from "./villagers";

// The detections on the live village: every box of the recorded frame, on the object it
// was found on. A box keeps its recorded size and its place around the object, so the
// boxes of buildings, trees and mines lie where the detector drew them, and those of
// villagers go with the villagers. The rebuilt map ends where the game's bottom panel
// began; what the detector saw past it (trees beside the panel) has no box here.

export type Detections = {
  mesh: THREE.Mesh;
  /** The entities with a box on the map. */
  shown: readonly TurnEntity[];
  update: (S: SceneState) => void;
  /** Number of boxes on the village at the current landing. */
  landedCount: () => number;
  /** Top-left corner of an entity's box, in world coordinates. */
  topLeft: (e: TurnEntity, out: THREE.Vector3) => THREE.Vector3;
  /** The shown entities with their boxes as they are now. */
  current: () => TurnEntity[];
};

/** `x`, `y`: the box's top-left corner from its anchor, in frame pixels. */
type Tracked = { entity: TurnEntity; anchor: GroundPoint; x: number; y: number; delay: number };

/** The picture plane of the game camera. */
type PictureAxes = { right: THREE.Vector3; up: THREE.Vector3 };

const centreOf = (e: TurnEntity): THREE.Vector2 => new THREE.Vector2(e.x + e.w / 2, e.y + e.h / 2);

const trackEntities = (data: TurnData, layout: Layout, workers: readonly Worker[]): Tracked[] => {
  const { W, H, toGround, toScreen, tc, playBottom } = layout;
  const aspect = H / W;
  const townCenter = centreOf(tc.entity);
  const maxDistance = Math.hypot(1, aspect) / 2;
  const handles = new Map(workers.map((w) => [w.entity, w.handle]));

  return data.entities.map((recorded, i) => {
    const placement = layout.placements.find((p) => p.entity === recorded);
    const entity = { ...recorded, h: THREE.MathUtils.clamp(playBottom / H - recorded.y, 0, recorded.h) };
    const stands = placement ?? toGround((entity.x + entity.w / 2) * W, (entity.y + entity.h) * H);
    const { sx, sy } = toScreen(stands.x, stands.z);
    // The boxes land outwards from the Town Center.
    const away = centreOf(entity).sub(townCenter);
    const distance = Math.hypot(away.x, away.y * aspect) / maxDistance;
    const delay = Math.min(1, distance * 0.9 + (((i * 7919) % 97) / 97) * 0.1);

    return { entity, anchor: handles.get(recorded)?.anchor ?? stands, x: entity.x * W - sx, y: entity.y * H - sy, delay };
  });
};

export const createDetections = (data: TurnData, layout: Layout, workers: readonly Worker[], { right, up }: PictureAxes): Detections => {
  const { W, H, tw, toScreen } = layout;
  const worldPerPixel = Math.SQRT2 / tw;
  const tracked = trackEntities(data, layout, workers);
  const onMap = tracked.filter(({ entity }) => entity.h > 0);
  const byEntity = new Map(tracked.map((t) => [t.entity, t]));
  const boxes = createBoxes(
    tracked.map(({ entity, x, y, delay }) => ({
      x: x * worldPerPixel,
      y: y * worldPerPixel,
      w: entity.w * W * worldPerPixel,
      h: entity.h * H * worldPerPixel,
      color: new THREE.Color(categoryColor(entity.cat)),
      delay,
    })),
  );

  const landedCount = (): number =>
    tracked.filter(({ delay }) => (boxes.uniforms.uLand.value - delay * LAND_DELAY_SPAN) / LAND_DURATION > 0.95).length;

  const topLeft = (e: TurnEntity, out: THREE.Vector3): THREE.Vector3 => {
    const box = byEntity.get(e);

    if (!box) {
      return out;
    }

    return out
      .set(box.anchor.x, 0, box.anchor.z)
      .addScaledVector(right, box.x * worldPerPixel)
      .addScaledVector(up, -box.y * worldPerPixel);
  };

  const current = (): TurnEntity[] =>
    onMap.map(({ entity, anchor, x, y }) => {
      const { sx, sy } = toScreen(anchor.x, anchor.z);

      return { ...entity, x: (sx + x) / W, y: (sy + y) / H };
    });

  const update = (S: SceneState): void => {
    boxes.uniforms.uLand.value = S.boxes.rise;
    boxes.uniforms.uAlpha.value = S.boxes.alpha;
    boxes.mesh.visible = S.boxes.alpha > 0.001 && S.boxes.rise > 0.001;

    if (boxes.mesh.visible) {
      tracked.forEach(({ anchor }, i) => boxes.anchors.setXYZ(i, anchor.x, 0, anchor.z));
      boxes.anchors.needsUpdate = true;
    }
  };

  return { mesh: boxes.mesh, shown: onMap.map(({ entity }) => entity), update, landedCount, topLeft, current };
};
