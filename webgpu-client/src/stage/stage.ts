import type { OrbitCamera } from './camera';
import type { LocalBoids } from './boids';

export interface LocalStage {
    camera: OrbitCamera;
    boids: LocalBoids;
}
