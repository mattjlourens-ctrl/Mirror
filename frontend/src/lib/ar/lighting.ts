/**
 * Studio lighting shared by the try-on scene and the model preview.
 *
 * The front of a generated model is textured with the product photo, which
 * already shows the frame as lit in the studio. Light that adds up to much more
 * than 1 on a surface facing the camera would light it a second time and turn
 * black acetate grey, so the sum of these intensities is calibrated for roughly
 * unit exposure there (tools/visual_fidelity.py compares a registered render
 * with the photo). The room environment matters most for metal parts, which
 * show only reflections; the key light from above gives the shape some shading.
 */
import type * as ThreeModule from "three";

export const LIGHTING = {
  environment: 0.5,  // RoomEnvironment reflections and ambient
  hemisphere: 0.35,  // sky white, ground grey
  key: 0.7,          // directional, above and in front of the viewer
} as const;

type Three = typeof ThreeModule;
type RoomEnvironmentClass = new () => ThreeModule.Scene;

/** Add the lights and environment to `scene`; returns the environment texture to dispose. */
export function applyStudioLighting(
  THREE: Three,
  RoomEnvironment: RoomEnvironmentClass,
  renderer: ThreeModule.WebGLRenderer,
  scene: ThreeModule.Scene,
): ThreeModule.Texture {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const room = new RoomEnvironment();
  const environment = pmrem.fromScene(room, 0.04).texture;
  room.traverse((object) => {
    if (object instanceof THREE.Mesh) object.geometry.dispose();
  });
  pmrem.dispose();
  scene.environment = environment;
  scene.environmentIntensity = LIGHTING.environment;
  const key = new THREE.DirectionalLight(0xffffff, LIGHTING.key);
  key.position.set(0, 1, 0.6);
  scene.add(key, new THREE.HemisphereLight(0xffffff, 0x8a8a8a, LIGHTING.hemisphere));
  return environment;
}
