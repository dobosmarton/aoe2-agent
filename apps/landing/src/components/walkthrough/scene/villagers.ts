import * as THREE from "three";

import type { Placement } from "./layout";
import type { ObjectKind } from "./selectable";
import type { SpriteHandle, SpriteLayer } from "./sprites";
import type { TurnEntity } from "./types";

// The village economy. Every villager has a job, as in the game: it works at a tree,
// a gold or stone mine, or its farm until it carries a full load, walks the load to
// the nearest building that accepts it (lumber camp, mining camp, mill, or the Town
// Center, which accepts everything), drops it, and walks back. Walks follow a path
// around buildings, trees and mines. Each villager starts its loop where the detector
// saw it: at work when it stood at a resource, otherwise on its way along the path
// it stood on. The loop is shortened for the page; a real load takes 20 to 30 s.

export type Point = { x: number; z: number };
type Load = "wood" | "gold" | "stone" | "food";
type Task = "chop" | "mine" | "farm";
type Gender = "m" | "f";

/** Tiles per second, a villager's speed in the game. */
const SPEED = 0.8;
/** Tiles per full walk cycle. */
const STRIDE = 1.3;
/** Frames per animation in the atlas. */
const FRAMES = 12;
/** Work animation playback, frames per second. */
const FPS = 12;
/** Seconds at the drop site: the load is handed over, then the villager turns round. */
const DROP = 0.5;
/** Seconds of `DROP` spent handing the load over, before the turn. */
const HAND_OVER = 0.25;
/** Facings the game stores for a unit (see `facingFor`). */
const FACINGS = 16;
const HALF_TURN = FACINGS / 2;
/** A corner of a route is rounded over this much of the route (tiles) to each side of it. */
const CORNER = 0.3;
/** Path grid cell, in tiles. */
const CELL = 0.25;
/** A villager this close to a resource (tiles) is working it. */
const AT_RESOURCE = 1.8;
/** Added to a villager's distance to a farm when it is already gathering, so it farms only when no one else is left. */
const GATHERER_PENALTY = 100;
/** Path cost per cell of crossing another villager's field. */
const FOREIGN_FIELD_COST = 60;
/** Path cost of a diagonal step (about √2). */
const DIAGONAL_STEP = 1.414;
/** Routes shorter than this (tiles) are worked standing still. */
const MIN_ROUTE = 0.05;
/** What a villager carries when it is full, as in the game before the Wheelbarrow. */
const CAPACITY = 10;
/** Every third villager is a woman. */
const FEMALE_EVERY = 3;

/** What the game calls a villager that gathers this. */
const JOB_NAMES = { wood: "lumberjack", gold: "gold_miner", stone: "stone_miner", food: "farmer" } as const satisfies Record<Load, string>;

const GATHERED_LOADS: readonly Load[] = ["wood", "gold", "stone"];

const DROP_SITES: Record<Load, string[]> = {
  wood: ["lumber_camp", "town_center"],
  gold: ["mining_camp", "town_center"],
  stone: ["mining_camp", "town_center"],
  food: ["mill", "town_center"],
};

const IS_RESOURCE: Record<Load, (p: Placement) => boolean> = {
  wood: (p) => p.kind === "tree",
  gold: (p) => p.entity.cls === "gold_mine",
  stone: (p) => p.entity.cls === "stone_mine",
  food: () => false,
};

/** Debug: per farm, the farmers assigned and every villager standing on it now; the number of villagers per load; each route's length. */
export type VillagerCheck = {
  farms: { farmers: number; standing: number }[];
  jobs: Record<string, number>;
  routes: number[];
};

/** A villager as the visitor selects it. */
export type Worker = {
  handle: SpriteHandle;
  kind: ObjectKind;
  /** The detection it was placed from. */
  entity: TurnEntity;
  gender: Gender;
  /** Whether it works a field. */
  farms: boolean;
  load: (time: number) => { icon: Load; amount: number };
};

export type Villagers = {
  update: (time: number) => void;
  workers: Worker[];
  grid: PathGrid;
  check: () => VillagerCheck;
};

/** AoE2 facing for a ground direction: the game stores 16 facings clockwise on
 * screen from facing right (0), through facing the viewer (4), left (8) and away (12). */
export const facingFor = (dx: number, dz: number): number => {
  // Ground to screen: right is x - z, down is (x + z) / 2.
  const angle = Math.atan2((dx + dz) / 2, dx - dz);

  return THREE.MathUtils.euclideanModulo(Math.round(angle / (Math.PI / HALF_TURN)), FACINGS);
};

/** The atlas keeps four facings for work animations and eight for carrying. */
const WORK_FACINGS = [2, 6, 10, 14];

export const workFacing = (facing: number): number => {
  const gap = (k: number): number => Math.min(Math.abs(k - facing), FACINGS - Math.abs(k - facing));

  return WORK_FACINGS.reduce((best, k) => (gap(k) < gap(best) ? k : best), 2);
};

const carryFacing = (facing: number): number => (Math.round(facing / 2) * 2) % FACINGS;

const dist = (a: Point, b: Point): number => Math.hypot(a.x - b.x, a.z - b.z);

const nearestOf = <T extends Point>(list: readonly T[], p: Point): T | null =>
  list.reduce<T | null>((best, q) => (best === null || dist(q, p) < dist(best, p) ? q : best), null);

const lengthOf = (path: readonly Point[]): number => path.reduce((sum, q, k) => (k ? sum + dist(path[k - 1], q) : 0), 0);

type Heap = {
  size: () => number;
  push: (cell: number, score: number) => void;
  /** Removes and returns the lowest-scored cell. */
  pop: () => number;
};

/** Binary min-heap of cells by score. */
const createHeap = (): Heap => {
  const cells: number[] = [];
  const scores: number[] = [];

  const swap = (a: number, b: number): void => {
    [cells[a], cells[b]] = [cells[b], cells[a]];
    [scores[a], scores[b]] = [scores[b], scores[a]];
  };

  const siftUp = (start: number): void => {
    for (let i = start; i > 0; ) {
      const up = (i - 1) >> 1;

      if (scores[up] <= scores[i]) {
        break;
      }

      swap(i, up);
      i = up;
    }
  };

  const siftDown = (start: number): void => {
    for (let i = start; ; ) {
      const left = 2 * i + 1;
      const right = left + 1;
      let smallest = i;

      if (left < cells.length && scores[left] < scores[smallest]) {
        smallest = left;
      }

      if (right < cells.length && scores[right] < scores[smallest]) {
        smallest = right;
      }

      if (smallest === i) {
        break;
      }

      swap(i, smallest);
      i = smallest;
    }
  };

  return {
    size: () => cells.length,
    push: (cell: number, score: number): void => {
      cells.push(cell);
      scores.push(score);
      siftUp(cells.length - 1);
    },
    pop: (): number => {
      const top = cells[0];
      const lastCell = cells.pop();
      const lastScore = scores.pop();

      if (lastCell === undefined || lastScore === undefined) {
        throw new Error("pop from an empty heap");
      }

      if (cells.length) {
        cells[0] = lastCell;
        scores[0] = lastScore;
        siftDown(0);
      }

      return top;
    },
  };
};

type PathGrid = {
  /** A walk from `from` to `to` around obstacles, as few straight legs as possible. */
  path: (from: Point, to: Point, farm: number) => Point[];
  farms: Placement[];
  /** Whether a villager working `farm` (or -1) may stand at p. */
  open: (p: Point, farm: number) => boolean;
  /** The nearest point off buildings, trees, mines and fields. */
  nearestOpen: (p: Point) => Point;
};

// `farm` below is the index of the field a villager works, or -1: it may cross its own.
const createGrid = (placements: readonly Placement[], corners: readonly Point[]): PathGrid => {
  const x0 = Math.min(...corners.map((c) => c.x)) - 1;
  const z0 = Math.min(...corners.map((c) => c.z)) - 1;
  const nx = Math.ceil((Math.max(...corners.map((c) => c.x)) + 1 - x0) / CELL);
  const nz = Math.ceil((Math.max(...corners.map((c) => c.z)) + 1 - z0) / CELL);
  const blocked = new Uint8Array(nx * nz);
  const farmOf = new Int16Array(nx * nz).fill(-1);
  const farms = placements.filter((p) => p.kind === "farm");

  const mark = (p: Placement, half: number, apply: (cell: number) => void): void => {
    const i0 = Math.max(0, Math.floor((p.x - half - x0) / CELL));
    const i1 = Math.min(nx - 1, Math.floor((p.x + half - x0) / CELL));
    const k0 = Math.max(0, Math.floor((p.z - half - z0) / CELL));
    const k1 = Math.min(nz - 1, Math.floor((p.z + half - z0) / CELL));

    for (let k = k0; k <= k1; k++) {
      for (let i = i0; i <= i1; i++) {
        apply(k * nx + i);
      }
    }
  };

  const block = (cell: number): void => {
    blocked[cell] = 1;
  };

  for (const p of placements) {
    if (p.kind === "building") {
      mark(p, p.size / 2 + 0.1, block);
    } else if (p.kind === "tree") {
      mark(p, 0.4, block);
    } else if (p.kind === "mine") {
      mark(p, 0.6, block);
    }
  }

  farms.forEach((f, n) => {
    mark(f, f.size / 2, (cell) => {
      farmOf[cell] = n;
    });
  });

  const isBlocked = (cell: number): boolean => blocked[cell] === 1;

  const cellOf = (p: Point): number => {
    const i = THREE.MathUtils.clamp(Math.floor((p.x - x0) / CELL), 0, nx - 1);
    const k = THREE.MathUtils.clamp(Math.floor((p.z - z0) / CELL), 0, nz - 1);

    return k * nx + i;
  };

  const centre = (cell: number): Point => ({ x: x0 + ((cell % nx) + 0.5) * CELL, z: z0 + (Math.floor(cell / nx) + 0.5) * CELL });
  // Fields can be crossed in the game, but paths here keep off other villagers' fields
  // unless there is no other way.
  const cost = (cell: number, farm: number): number => (farmOf[cell] >= 0 && farmOf[cell] !== farm ? FOREIGN_FIELD_COST : 1);

  const open = (p: Point, farm: number): boolean => {
    const cell = cellOf(p);

    return !isBlocked(cell) && (farmOf[cell] === -1 || farmOf[cell] === farm);
  };

  /** The nearest free cell, searching outwards. */
  const free = (p: Point): number => {
    const start = cellOf(p);

    if (!isBlocked(start)) {
      return start;
    }

    const seen = new Set([start]);
    const queue = [start];

    for (let cell = queue.shift(); cell !== undefined; cell = queue.shift()) {
      if (!isBlocked(cell)) {
        return cell;
      }

      for (const n of [cell - 1, cell + 1, cell - nx, cell + nx]) {
        if (n >= 0 && n < nx * nz && !seen.has(n)) {
          seen.add(n);
          queue.push(n);
        }
      }
    }

    return start;
  };

  /** Whether a straight walk from a to b stays clear (and off other fields). */
  const clear = (a: Point, b: Point, farm: number): boolean => {
    const steps = Math.ceil(dist(b, a) / (CELL * 0.5));

    for (let s = 1; s < steps; s++) {
      const cell = cellOf({ x: a.x + ((b.x - a.x) * s) / steps, z: a.z + ((b.z - a.z) * s) / steps });

      if (isBlocked(cell) || cost(cell, farm) > 1) {
        return false;
      }
    }

    return true;
  };

  /** A* from start to goal over the grid, 8-connected; returns each reached cell's predecessor (-1 for none). */
  const search = (start: number, goal: number, farm: number): Int32Array => {
    const costSoFar = new Float32Array(nx * nz).fill(Infinity);
    const cameFrom = new Int32Array(nx * nz).fill(-1);
    const gx = goal % nx;
    const gz = Math.floor(goal / nx);

    // Octile distance to the goal, in cells.
    const estimate = (cell: number): number => {
      const dx = Math.abs((cell % nx) - gx);
      const dz = Math.abs(Math.floor(cell / nx) - gz);

      return Math.max(dx, dz) + 0.414 * Math.min(dx, dz);
    };

    const frontier = createHeap();

    frontier.push(start, estimate(start));
    costSoFar[start] = 0;

    while (frontier.size()) {
      const cell = frontier.pop();

      if (cell === goal) {
        break;
      }

      const ci = cell % nx;
      const ck = Math.floor(cell / nx);

      for (let dk = -1; dk <= 1; dk++) {
        for (let di = -1; di <= 1; di++) {
          if (di === 0 && dk === 0) {
            continue;
          }

          const i = ci + di;
          const k = ck + dk;

          if (i < 0 || k < 0 || i >= nx || k >= nz) {
            continue;
          }

          const n = k * nx + i;
          const diagonal = di !== 0 && dk !== 0;

          // No cutting corners past a blocked cell.
          if (isBlocked(n) || (diagonal && (isBlocked(ck * nx + i) || isBlocked(k * nx + ci)))) {
            continue;
          }

          const step = (diagonal ? DIAGONAL_STEP : 1) * cost(n, farm);

          if (costSoFar[cell] + step < costSoFar[n]) {
            costSoFar[n] = costSoFar[cell] + step;
            cameFrom[n] = cell;
            frontier.push(n, costSoFar[n] + estimate(n));
          }
        }
      }
    }

    return cameFrom;
  };

  /** Skips every corner a straight walk can cut. */
  const pullTaut = (raw: readonly Point[], farm: number): Point[] => {
    const taut = [raw[0]];

    for (let a = 0; a < raw.length - 1; ) {
      let b = raw.length - 1;

      while (b > a + 1 && !clear(raw[a], raw[b], farm)) {
        b--;
      }

      taut.push(raw[b]);
      a = b;
    }

    return taut;
  };

  const path = (from: Point, to: Point, farm: number): Point[] => {
    const start = free(from);
    const goal = free(to);
    const cameFrom = search(start, goal, farm);
    const cells: number[] = [];

    for (let cell = goal; cell !== -1; cell = cell === start ? -1 : cameFrom[cell]) {
      cells.unshift(cell);
    }

    // Unreachable: walk straight.
    if (cells[0] !== start) {
      return [from, to];
    }

    return pullTaut([from, ...cells.slice(1, -1).map(centre), to], farm);
  };

  const nearestOpen = (p: Point): Point => {
    if (open(p, -1)) {
      return p;
    }

    for (let r = CELL; r < 6; r += CELL) {
      for (let a = 0; a < 16; a++) {
        const q = { x: p.x + Math.cos((a * Math.PI) / 8) * r, z: p.z + Math.sin((a * Math.PI) / 8) * r };

        if (open(q, -1)) {
          return q;
        }
      }
    }

    return p;
  };

  return { path, farms, open, nearestOpen };
};

type Routes = {
  resources: (load: Load) => Placement[];
  /** The drop point for a load picked up at p. */
  dropFor: (load: Load, p: Point) => Point;
  /** The trip from the work spot (through `via`) to the drop point it reaches soonest. */
  trip: (work: Point, via: Point | null, load: Load, farm: number) => Point[];
};

const createRoutes = (placements: readonly Placement[], grid: PathGrid): Routes => {
  const resources = (load: Load): Placement[] => placements.filter(IS_RESOURCE[load]);

  /** The drop site for a load picked up at p: the nearest building that accepts it,
   * and the clear points just outside its footprint closest to p (never on someone
   * else's field), nearest first. */
  const dropsFor = (load: Load, p: Point, farm = -1): Point[] => {
    const sites = placements.filter((q) => q.kind === "building" && DROP_SITES[load].includes(q.entity.cls));
    const site = nearestOf(sites, p);

    if (site === null) {
      throw new Error(`No building accepts ${load}`);
    }

    const half = site.size / 2 + 0.3;
    const ring: Point[] = [];

    for (let u = -half; u <= half; u += 0.25) {
      ring.push({ x: site.x + u, z: site.z - half }, { x: site.x + u, z: site.z + half }, { x: site.x - half, z: site.z + u }, { x: site.x + half, z: site.z + u });
    }

    const clamped = { x: THREE.MathUtils.clamp(p.x, site.x - half, site.x + half), z: THREE.MathUtils.clamp(p.z, site.z - half, site.z + half) };
    const clearPoints = ring.filter((q) => grid.open(q, farm)).sort((a, b) => dist(a, p) - dist(b, p));

    return clearPoints.length ? clearPoints : [clamped];
  };

  const dropFor = (load: Load, p: Point): Point => dropsFor(load, p)[0];

  const trip = (work: Point, via: Point | null, load: Load, farm: number): Point[] => {
    const from = via ?? work;
    const head = via ? grid.path(work, via, farm) : [work];
    // A few spread-out candidates among the nearest points around the building.
    const candidates = dropsFor(load, from, farm)
      .filter((_, k) => k % 3 === 0)
      .slice(0, 5);
    const tails = candidates.map((drop) => grid.path(from, drop, farm));
    const tail = tails.reduce((best, t) => (lengthOf(t) < lengthOf(best) ? t : best));

    return [...head, ...tail.slice(1)];
  };

  return { resources, dropFor, trip };
};

/** Where a villager works and, when it was seen walking, the point of its route it was seen at. */
type WorkPlan = { load: Load; work: Point; facing: number; via: Point | null };

/**
 * Work spot to drop site, with the distance to each point. `startShift` and
 * `endShift`: how far the rounded route (see `placeAlong`) lies off its first and
 * last point.
 */
export type Route = { points: Point[]; along: number[]; length: number; startShift: Point; endShift: Point };

type Job = {
  handle: SpriteHandle;
  gender: Gender;
  task: Task;
  load: Load;
  /** Where it works, facing the resource. */
  work: Point;
  facing: number;
  route: Route;
  workTime: number;
  /** Where in its loop it starts, seconds. */
  offset: number;
  farm: Placement | null;
  phase: number;
  /** Which way it turns round at the drop site: 1 clockwise on screen, -1 the other way. */
  spin: 1 | -1;
};

/** The resource a villager stands at, nearest first, if any. */
const resourceAt = (v: Point, routes: Routes): { load: Load; resource: Placement } | undefined =>
  GATHERED_LOADS.map((load) => ({ load, resource: nearestOf(routes.resources(load), v) }))
    .filter((o): o is { load: Load; resource: Placement } => o.resource !== null && dist(o.resource, v) < AT_RESOURCE)
    .sort((a, b) => dist(a.resource, v) - dist(b.resource, v))[0];

/** Farms first: each takes the nearest villager not already chopping or mining. */
const assignFarmers = (farms: readonly Placement[], villagers: readonly Placement[], routes: Routes): Map<Placement, Placement> => {
  const farmByVillager = new Map<Placement, Placement>();
  const taken = new Set<Placement>();
  const pairs = farms
    .flatMap((farm) => villagers.map((v) => ({ farm, v, d: dist(farm, v) + (resourceAt(v, routes) ? GATHERER_PENALTY : 0) })))
    .sort((a, b) => a.d - b.d);

  for (const { farm, v } of pairs) {
    if (taken.has(farm) || farmByVillager.has(v)) {
      continue;
    }

    taken.add(farm);
    farmByVillager.set(v, farm);
  }

  return farmByVillager;
};

/** A spot a third of the way from the centre to a corner, facing across the field. */
const farmWork = (farm: Placement, i: number): WorkPlan => {
  const corner = (i * 3 + 1) % 4;
  const ox = (corner & 1 ? 1 : -1) * farm.size * 0.17;
  const oz = (corner & 2 ? 1 : -1) * farm.size * 0.17;

  return { load: "food", work: { x: farm.x + ox, z: farm.z + oz }, facing: workFacing(facingFor(-ox, -oz)), via: null };
};

/** The gathering job whose trip passes closest to where a villager stood. */
const closestDetour = (v: Point, routes: Routes): { load: Load; resource: Placement } =>
  GATHERED_LOADS.flatMap((load) =>
    routes.resources(load).map((resource) => {
      const drop = routes.dropFor(load, resource);

      return { load, resource, detour: dist(resource, v) + dist(v, drop) - dist(resource, drop) };
    }),
  ).sort((a, b) => a.detour - b.detour)[0];

/**
 * At a resource, that is the job. Seen in the open, it is on its way: the job whose
 * trip passes closest to where it stood, with the route bent through it. `crowd`
 * counts the villagers already at each resource, so they spread around it.
 */
const gatherWork = (v: Placement, routes: Routes, grid: PathGrid, crowd: Map<Placement, number>): WorkPlan => {
  const atResource = resourceAt(v, routes);
  const { load, resource } = atResource ?? closestDetour(v, routes);
  const via = atResource ? null : grid.nearestOpen(v);
  // Stand at the side of the resource facing the drop site, fanned out when shared.
  const sharers = crowd.get(resource) ?? 0;

  crowd.set(resource, sharers + 1);

  const drop = routes.dropFor(load, resource);
  const toward = Math.atan2(drop.z - resource.z, drop.x - resource.x) + (sharers % 2 ? 1 : -1) * Math.ceil(sharers / 2) * 0.9;
  const reach = load === "wood" ? 0.55 : 0.8;
  const work = { x: resource.x + Math.cos(toward) * reach, z: resource.z + Math.sin(toward) * reach };

  return { load, work, facing: workFacing(facingFor(resource.x - work.x, resource.z - work.z)), via };
};

/** Where in its loop a villager starts: at work, or where it was seen on its route. */
const startOffset = (route: Route, via: Point | null, i: number, workTime: number): number => {
  if (via) {
    // Half are seen carrying a load in, half heading back out.
    const seenAt = route.points.find((p) => p.x === via.x && p.z === via.z) ?? route.points[0];
    const s = route.along[route.points.indexOf(seenAt)];
    const walk = route.length / SPEED;

    return i % 2 === 0 ? workTime + s / SPEED : workTime + walk + DROP + (route.length - s) / SPEED;
  }

  return (i * 1.37) % workTime;
};

/** The route leg that distance d lies on, as the index of the leg's end point. */
const legAt = (route: Route, d: number): number => {
  let k = 1;

  while (k < route.points.length - 1 && route.along[k] < d) {
    k++;
  }

  return k;
};

/** Writes the point at distance d along the route's straight legs. Past either end, the end leg runs on. */
const pointAlong = (route: Route, d: number, out: Point): void => {
  const k = legAt(route, d);
  const a = route.points[k - 1];
  const b = route.points[k];
  const leg = route.along[k] - route.along[k - 1] || 1;
  const t = (d - route.along[k - 1]) / leg;

  out.x = a.x + (b.x - a.x) * t;
  out.z = a.z + (b.z - a.z) * t;
};

// Scratch points: one on the route, the rounded route, and the ends of the stretch it averages.
const sample: Point = { x: 0, z: 0 };
const mean: Point = { x: 0, z: 0 };
const behind: Point = { x: 0, z: 0 };
const ahead: Point = { x: 0, z: 0 };

/** Writes the mean of the route over `CORNER` to each side of distance d, with the end legs run on past the ends. */
const meanAround = (route: Route, d: number, out: Point): void => {
  const lo = d - CORNER;
  const hi = d + CORNER;
  const last = route.points.length - 1;
  let x = 0;
  let z = 0;

  // A leg is straight, so its mean over a stretch is the point halfway along the stretch.
  for (let k = legAt(route, lo); k <= last && route.along[k - 1] < hi; k++) {
    const s0 = k === 1 ? lo : Math.max(lo, route.along[k - 1]);
    const s1 = k === last ? hi : Math.min(hi, route.along[k]);

    if (s1 <= s0) {
      continue;
    }

    pointAlong(route, (s0 + s1) / 2, sample);
    x += sample.x * (s1 - s0);
    z += sample.z * (s1 - s0);
  }

  out.x = x / (2 * CORNER);
  out.z = z / (2 * CORNER);
};

export const createRoute = (points: Point[]): Route => {
  const along = [0];

  for (let k = 1; k < points.length; k++) {
    along.push(along[k - 1] + dist(points[k - 1], points[k]));
  }

  const route = { points, along, length: along[along.length - 1], startShift: { x: 0, z: 0 }, endShift: { x: 0, z: 0 } };
  const first = points[0];
  const last = points[points.length - 1];

  meanAround(route, 0, route.startShift);
  meanAround(route, route.length, route.endShift);

  route.startShift.x -= first.x;
  route.startShift.z -= first.z;
  route.endShift.x -= last.x;
  route.endShift.z -= last.z;

  return route;
};

/**
 * Puts `out` at distance d along the route and returns the facing of a villager that
 * walks there towards the drop site. Corners are rounded: the position is the mean of
 * the route over `CORNER` to each side, so a straight leg stays as it is and a corner
 * becomes an arc that the facing turns through. A corner close to an end pulls the
 * mean off that end; the route's shifts, blended along it, take that back, so the walk
 * still starts and ends on the route's points.
 */
const placeAlong = (route: Route, d: number, out: THREE.Vector3): number => {
  const { startShift, endShift, length } = route;
  const t = length > 0 ? d / length : 0;

  meanAround(route, d, mean);
  out.set(mean.x - THREE.MathUtils.lerp(startShift.x, endShift.x, t), 0, mean.z - THREE.MathUtils.lerp(startShift.z, endShift.z, t));

  // The direction of the walk: how the mean moves, less how the blended shift moves.
  pointAlong(route, d - CORNER, behind);
  pointAlong(route, d + CORNER, ahead);

  const drift = length > 0 ? (2 * CORNER) / length : 0;

  return facingFor(ahead.x - behind.x - (endShift.x - startShift.x) * drift, ahead.z - behind.z - (endShift.z - startShift.z) * drift);
};

/** The walk animation's frame after `d` tiles. */
const walkFrame = (d: number): number => Math.floor((d / STRIDE) * FRAMES) % FRAMES;

/** A step of the walk to the route's end: places `out` at distance d and returns the facing and walk frame there. */
export const walkAlong = (route: Route, d: number, out: THREE.Vector3): { facing: number; frame: number } => ({
  facing: placeAlong(route, d, out),
  frame: walkFrame(d),
});

/** Position `s` along the route back from the drop site; returns the facing, which is `placeAlong`'s turned round. */
const returnAt = (route: Route, s: number, out: THREE.Vector3): number =>
  (placeAlong(route, route.length - s, out) + HALF_TURN) % FACINGS;

/** Where a villager is in its loop: the seconds one walk takes, and the seconds since it last started work. */
const cycleOf = (job: Job, time: number): { walk: number; cycleTime: number } => {
  const walk = job.route.length / SPEED;
  const loop = job.workTime + 2 * walk + DROP;

  return { walk, cycleTime: (time + job.offset) % loop };
};

/** What the villager carries: it fills up at work and is handed over at the drop site. */
const carriedBy = (job: Job, time: number): number => {
  const { walk, cycleTime } = cycleOf(job, time);

  if (cycleTime < job.workTime) {
    return Math.floor((cycleTime / job.workTime) * CAPACITY);
  }

  return cycleTime < job.workTime + walk + HAND_OVER ? CAPACITY : 0;
};

const updateJob = (job: Job, time: number): void => {
  const { handle, route } = job;
  const { walk, cycleTime } = cycleOf(job, time);
  const working = cycleTime < job.workTime || route.length < MIN_ROUTE;

  if (working) {
    handle.anchor.set(job.work.x, 0, job.work.z);
    handle.name = `vil${job.gender}_${job.task}_d${job.facing}`;
    handle.frame = Math.floor(time * FPS + job.phase * 10);
  } else if (cycleTime < job.workTime + walk + DROP) {
    // Carrying the load to the drop site, handing it over, then turning round on the
    // spot through the facings in between.
    const sinceWork = cycleTime - job.workTime;
    const walked = Math.min(sinceWork, walk) * SPEED;
    const facing = placeAlong(route, walked, handle.anchor);
    const turned = (sinceWork - walk - HAND_OVER) / (DROP - HAND_OVER);

    if (turned > 0) {
      const steps = Math.min(HALF_TURN, Math.floor(turned * HALF_TURN) + 1);

      handle.name = `vil${job.gender}_walk_d${THREE.MathUtils.euclideanModulo(facing + job.spin * steps, FACINGS)}`;
      handle.frame = 0;
    } else {
      handle.name = `vil${job.gender}_carry_${job.load}_d${carryFacing(facing)}`;
      handle.frame = sinceWork < walk ? walkFrame(walked) : 0;
    }
  } else {
    // Walking back empty-handed.
    const walked = (cycleTime - job.workTime - walk - DROP) * SPEED;
    const facing = returnAt(route, walked, handle.anchor);

    handle.name = `vil${job.gender}_walk_d${facing}`;
    handle.frame = walkFrame(walked);
  }
};

const checkJobs = (jobs: readonly Job[], farms: readonly Placement[]): VillagerCheck => ({
  farms: farms.map((f) => ({
    farmers: jobs.filter((j) => j.farm === f).length,
    standing: jobs.filter((j) => Math.abs(j.handle.anchor.x - f.x) < f.size / 2 && Math.abs(j.handle.anchor.z - f.z) < f.size / 2).length,
  })),
  jobs: jobs.reduce<Record<string, number>>((n, j) => ({ ...n, [j.load]: (n[j.load] ?? 0) + 1 }), {}),
  routes: jobs.map((j) => Number(j.route.length.toFixed(1))),
});

export const createVillagers = (placements: readonly Placement[], corners: readonly Point[], sprites: Pick<SpriteLayer, "add">): Villagers => {
  const grid = createGrid(placements, corners);
  const routes = createRoutes(placements, grid);
  const villagers = placements.filter((p) => p.kind === "villager");
  const farms = grid.farms;
  const farmByVillager = assignFarmers(farms, villagers, routes);
  const crowd = new Map<Placement, number>();

  const jobs = villagers.map((v, i): Job => {
    const gender: Gender = i % FEMALE_EVERY === 0 ? "f" : "m";
    const farm = farmByVillager.get(v) ?? null;
    const { load, work, facing, via } = farm ? farmWork(farm, i) : gatherWork(v, routes, grid, crowd);
    const route = createRoute(routes.trip(work, via, load, farm ? farms.indexOf(farm) : -1));
    const workTime = 5 + (i % 4) * 0.9;
    const offset = startOffset(route, via, i, workTime);
    const task: Task = farm ? "farm" : load === "wood" ? "chop" : "mine";
    const handle = sprites.add(`vil${gender}_${task}_d${facing}`, work.x, 0, work.z, i * 3);

    return { handle, gender, task, load, work, facing, route, workTime, offset, farm, phase: i * 0.77, spin: i % 2 === 0 ? -1 : 1 };
  });

  const update = (time: number): void => {
    for (const job of jobs) {
      updateJob(job, time);
    }
  };

  const workers = jobs.map((job, i): Worker => ({
    handle: job.handle,
    kind: `${JOB_NAMES[job.load]}_${job.gender}`,
    entity: villagers[i].entity,
    gender: job.gender,
    farms: job.farm !== null,
    load: (time) => ({ icon: job.load, amount: carriedBy(job, time) }),
  }));

  return { update, workers, grid, check: () => checkJobs(jobs, farms) };
};
