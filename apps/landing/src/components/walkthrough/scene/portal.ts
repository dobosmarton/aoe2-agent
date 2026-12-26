import * as THREE from "three";

import type { Label } from "./labels";
import type { SceneState } from "./timeline";

// Act: the picked tile becomes the game. The canvas fades out around the tile, the camera
// changes to the village while nothing of it shows, and the canvas comes back clipped to
// the tile, which grows until it is the whole view. A lit frame rides on the clip's edge.

/** The tile's corner radius and the widest one on the way, CSS px. */
const TILE_RADIUS = 4;
const OPEN_RADIUS = 22;
/** The share of the opening after which the frame's fill and its rim are gone. */
const FILL_GONE = 0.45;
const RIM_FADES_FROM = 0.7;
/** Used until the tile has been measured. */
const DEFAULT_TILE_SIZE: [number, number] = [280, 30];

export type Portal = {
  /** `centre`: where the tile waits, in world coordinates. */
  update: (action: SceneState["action"], centre: THREE.Vector3, camera: THREE.Camera, width: number, height: number) => void;
};

/** `tile`: the picked tile's label, for its size. The frame goes right above the canvas. */
export const createPortal = (canvas: HTMLCanvasElement, tile: Label): Portal => {
  const frame = document.createElement("div");

  frame.className = "wt-portal";
  canvas.after(frame);

  const point = new THREE.Vector3();
  let written = "";

  /** The canvas as a whole, without the frame. */
  const showCanvas = (opacity: number): void => {
    const key = opacity.toFixed(3);

    if (key === written) {
      return;
    }

    written = key;
    canvas.style.opacity = key;
    canvas.style.clipPath = "";
    frame.style.opacity = "0";
  };

  /** The canvas inside the frame, `open` of the way from the tile to the view. */
  const showWindow = (inset: string, radius: string, open: number): void => {
    const key = `${inset} ${radius} ${open.toFixed(4)}`;

    if (key === written) {
      return;
    }

    written = key;
    canvas.style.opacity = "1";
    canvas.style.clipPath = `inset(${inset} round ${radius})`;
    frame.style.inset = inset;
    frame.style.borderRadius = radius;
    frame.style.opacity = (1 - THREE.MathUtils.smoothstep(open, RIM_FADES_FROM, 1)).toFixed(3);
    frame.style.setProperty("--wt-fill", (1 - THREE.MathUtils.smoothstep(open, 0, FILL_GONE)).toFixed(3));
  };

  const update: Portal["update"] = ({ on, entered, open }, centre, camera, width, height) => {
    if (entered < 0.5) {
      showCanvas(1 - on);

      return;
    }

    if (open > 0.999) {
      showCanvas(1);

      return;
    }

    point.copy(centre).project(camera);

    const [tileWidth, tileHeight] = tile.size ?? DEFAULT_TILE_SIZE;
    const x = (point.x * 0.5 + 0.5) * width;
    const y = (-point.y * 0.5 + 0.5) * height;
    // Every edge travels from the tile's to the view's.
    const edge = (from: number): string => `${Math.max(0, from * (1 - open)).toFixed(1)}px`;
    const inset = [
      edge(y - tileHeight / 2),
      edge(width - x - tileWidth / 2),
      edge(height - y - tileHeight / 2),
      edge(x - tileWidth / 2),
    ].join(" ");
    const radius = THREE.MathUtils.lerp(TILE_RADIUS, OPEN_RADIUS, Math.sin(open * Math.PI));

    showWindow(inset, `${radius.toFixed(1)}px`, open);
  };

  return { update };
};
