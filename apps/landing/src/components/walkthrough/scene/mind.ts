import * as THREE from "three";

import type { Fact } from "../chapters";
import type { Board } from "./board";
import { createPublish, PLATE_W, type Publish } from "./publish";
import type { SceneState } from "./timeline";
import type { TurnData } from "./types";

// The mind: what the agent makes of the village, as objects over it. Its frame faces the
// game camera, on the viewer's side. Perception happens at the station: the game window's
// plane through the village (board.ts), 16 units wide.

export const MIND = {
  /** Where the Perception plate seals, in the station's units. */
  plate: new THREE.Vector3(3.4, 6.6, 2),
  /** Where it hangs while the policy reads it: over the village's left, and its width. */
  dock: new THREE.Vector3(-3, 3.3, 2),
  dockWidth: 4.6,
};

/** The plane through the village's centre, facing the game camera, in the mind's local frame. */
export type VillagePlane = {
  z: number;
  /** The window's scale there: it covers exactly the ground it shows. */
  scale: number;
};

export type Mind = {
  group: THREE.Group;
  /** The window's plane through the village. */
  station: THREE.Group;
  /** The published plate. */
  plate: THREE.Object3D;
  update: (S: SceneState) => void;
  /** Publishes these detections: draws them on the sheets and the plate. */
  setPublished: Publish["draw"];
  /** Writes the plate's line for `fact` in world coordinates. */
  factAt: (fact: Fact, out: THREE.Vector3) => THREE.Vector3;
};

/** The plate's way from where it seals to its dock. */
const plateCurve = (from: THREE.Vector3, to: THREE.Vector3): THREE.QuadraticBezierCurve3 =>
  new THREE.QuadraticBezierCurve3(from.clone(), from.clone().lerp(to, 0.5).add(new THREE.Vector3(0, 0.8, 0.6)), to.clone());

export const createMind = (data: TurnData, board: Board, mono: string, village: VillagePlane): Mind => {
  const group = new THREE.Group();

  group.name = "mind";

  const station = new THREE.Group();

  station.name = "station";
  station.position.set(0, 0, village.z);
  station.scale.setScalar(village.scale);
  group.add(station);

  station.add(board.group);

  const publish = createPublish(data, mono, {
    W: board.W,
    H: board.H,
    hudCentre: board.hud.position.clone(),
    hudSize: board.hudSize,
  });

  group.add(publish.group);

  const toMind = (point: THREE.Vector3): THREE.Vector3 => point.clone().multiplyScalar(village.scale).add(station.position);
  const plateAt = toMind(MIND.plate);
  const plateWay = plateCurve(plateAt, toMind(MIND.dock));
  const dockScale = (MIND.dockWidth * village.scale) / PLATE_W;

  const update = (S: SceneState): void => {
    station.visible = S.reading.on > 0.001;

    publish.update(
      { lift: S.sheets.lift, seal: S.sheets.seal, travel: S.card.travel, on: S.card.on, filter: S.decide.filter },
      { board: station.position, scale: village.scale, plate: plateAt, way: plateWay, dockScale },
    );
  };

  return { group, station, plate: publish.plate, update, setPublished: publish.draw, factAt: publish.factAt };
};
