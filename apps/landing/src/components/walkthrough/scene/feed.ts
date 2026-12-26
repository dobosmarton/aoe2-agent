import * as THREE from "three";

// The capture: the live village as the agent's perceive loop grabs it, a still picture
// of the game window ten times a second. The detector's floors (stack.ts) show it.

const CAPTURE_INTERVAL = 0.1;
/** The width the detector scales the window to. */
export const FEED_WIDTH = 1280;

export type Feed = {
  texture: THREE.Texture;
  /** Takes the next picture once it is due; returns whether it did. */
  update: (time: number) => boolean;
  dispose: () => void;
};

type FeedParts = {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  /** Sees exactly the game window. */
  camera: THREE.PerspectiveCamera;
  /** Not part of the game: left out of the picture. */
  hidden: readonly THREE.Object3D[];
};

export const createFeed = ({ renderer, scene, camera, hidden }: FeedParts): Feed => {
  const target = new THREE.WebGLRenderTarget(FEED_WIDTH, Math.round(FEED_WIDTH / camera.aspect), {
    colorSpace: THREE.SRGBColorSpace,
    generateMipmaps: true,
    minFilter: THREE.LinearMipmapLinearFilter,
  });
  let takenAt = Number.NEGATIVE_INFINITY;

  const update = (time: number): boolean => {
    if (Math.abs(time - takenAt) < CAPTURE_INTERVAL) {
      return false;
    }

    takenAt = time;

    const shown = hidden.filter((object) => object.visible);

    for (const object of shown) {
      object.visible = false;
    }

    renderer.setRenderTarget(target);
    renderer.clear();
    renderer.render(scene, camera);
    renderer.setRenderTarget(null);

    for (const object of shown) {
      object.visible = true;
    }

    return true;
  };

  return { texture: target.texture, update, dispose: () => target.dispose() };
};
