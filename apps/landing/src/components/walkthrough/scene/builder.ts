import type { GroundPoint } from "./layout";
import type { ObjectKind } from "./selectable";
import type { SpriteHandle, SpriteLayer } from "./sprites";
import { createRoute, facingFor, type Point, type Route, type Villagers, walkAlong, workFacing } from "./villagers";

// The villager that builds the new house, as in the game: it stands idle near the spot
// while the agent chooses where to build, walks to the site once the click has put it
// down, and hammers at its edge until the house stands. It is one of the village's own
// villagers, called off its job.

/** How far the builder stands from the middle of the 2 x 2 site at work, tiles. */
const WORK_DISTANCE = 1.35;
/** How far from the site it waits, tiles. */
const WAIT_DISTANCES = [3, 2.6, 3.4, 2.2];
const WAIT_DIRECTIONS = 24;
/** A walk this much longer than a straight one goes round something. */
const DETOUR = 1.05;
/** Hammer animation playback, frames per second. */
const HAMMER_FPS = 12;

export type BuilderState = {
  /** The Act and Verify chapters: the builder is off its job. */
  on: boolean;
  /** 0 waiting, 1 at the site. */
  walk: number;
  /** The house is under construction. */
  building: boolean;
};

export type Builder = {
  handle: SpriteHandle;
  kind: ObjectKind;
  update: (time: number, state: BuilderState) => void;
};

const distance = (a: Point, b: Point): number => Math.hypot(a.x - b.x, a.z - b.z);

/**
 * A straight walk to the front left edge of the site, from open ground on the same side.
 * The ledger of the Verify chapter hangs on the right, and a builder in front is never
 * hidden by the scaffold.
 */
const planWalk = (site: GroundPoint, { grid }: Villagers): Route => {
  const work = { x: site.x + 0.2, z: site.z + WORK_DISTANCE };
  const frontLeft = (p: Point): number => p.z - site.z + (p.x - site.x) * 0.5;
  const starts = WAIT_DISTANCES.flatMap((reach) =>
    Array.from({ length: WAIT_DIRECTIONS }, (_, k) => {
      const a = (k / WAIT_DIRECTIONS) * Math.PI * 2;

      return { x: site.x + Math.cos(a) * reach, z: site.z + Math.sin(a) * reach };
    })
      .filter((p) => grid.open(p, -1) && frontLeft(p) > WORK_DISTANCE)
      .sort((a, b) => frontLeft(b) - frontLeft(a)),
  );
  const routes = starts.map((start) => createRoute(grid.path(start, work, -1)));

  return routes.find((r) => r.length < distance(r.points[0], work) * DETOUR) ?? routes.at(0) ?? createRoute([{ x: site.x, z: site.z + 3 }, work]);
};

export const createBuilder = (site: GroundPoint, villagers: Villagers, sprites: Pick<SpriteLayer, "add">): Builder => {
  const route = planWalk(site, villagers);
  const start = route.points[0];
  const end = route.points[route.points.length - 1];

  // The nearest villager that does not leave a field empty.
  const worker = villagers.workers
    .filter((w) => !w.farms)
    .reduce((best, w) => (distance(w.handle.anchor, site) < distance(best.handle.anchor, site) ? w : best));
  const prefix = `vil${worker.gender}`;
  const facing = workFacing(facingFor(site.x - end.x, site.z - end.z));
  const handle = sprites.add(`${prefix}_walk_d4`, start.x, 0, start.z);

  const update = (time: number, { on, walk, building }: BuilderState): void => {
    handle.visible = on;
    worker.handle.visible = !on;

    if (!on) {
      return;
    }

    if (walk <= 0) {
      // Facing the reader, as an idle villager waits.
      handle.anchor.set(start.x, 0, start.z);
      handle.name = `${prefix}_walk_d4`;
      handle.frame = 0;
    } else if (walk < 1) {
      const step = walkAlong(route, walk * route.length, handle.anchor);

      handle.name = `${prefix}_walk_d${step.facing}`;
      handle.frame = step.frame;
    } else {
      handle.anchor.set(end.x, 0, end.z);
      handle.name = building ? `${prefix}_build_d${facing}` : `${prefix}_walk_d${facing}`;
      handle.frame = building ? Math.floor(time * HAMMER_FPS) : 0;
    }
  };

  update(0, { on: false, walk: 0, building: false });

  return { handle, kind: `builder_${worker.gender}`, update };
};
