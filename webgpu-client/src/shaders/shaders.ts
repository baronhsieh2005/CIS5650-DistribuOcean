import { mat3, quat, vec3 } from 'wgpu-matrix';
import { NETWORK_GEOMETRY_SCALE, NETWORK_HEADING_DEADBAND_STEPS, NETWORK_SCENE_UP,
    NETWORK_SWIM_START_Z, NETWORK_SWIM_TAIL_Z, NETWORK_SWIM_WAVE_RADIANS } from '../config';
import localBoidsComputeRaw from './boids.wgsl?raw';
import boidRenderRaw from './boids_render.wgsl?raw';
import networkOrientationRaw from './network_orientation.wgsl?raw';
import networkInterpolationRaw from './network_interpolation.wgsl?raw';
import networkSwimmingRaw from './network_swimming.wgsl?raw';
import networkBoidRenderRaw from './network_boid_render.wgsl?raw';
import packetDecodeComputeRaw from './parse_packet_compute.wgsl?raw';

// Build the fixed unknown-heading fallback once, not in every vertex invocation.
const defaultForward = [1, 0, 0];
const defaultUp = Math.abs(vec3.dot(NETWORK_SCENE_UP, defaultForward)) > 0.999
    ? [0, 1, 0] : NETWORK_SCENE_UP;
const defaultX = vec3.normalize(vec3.cross(defaultUp, defaultForward));
const defaultY = vec3.cross(defaultForward, defaultX);
const defaultOrientation = quat.normalize(quat.fromMat(mat3.create(
    defaultX[0], defaultX[1], defaultX[2], defaultY[0], defaultY[1], defaultY[2],
    defaultForward[0], defaultForward[1], defaultForward[2])));
const networkConfiguration = `
const NETWORK_SCENE_UP: vec3<f32> = vec3f(${NETWORK_SCENE_UP.join(', ')});
const NETWORK_DEFAULT_ORIENTATION: vec4<f32> = vec4f(${Array.from(defaultOrientation).join(', ')});
const NETWORK_GEOMETRY_SCALE: f32 = ${NETWORK_GEOMETRY_SCALE};
const NETWORK_HEADING_DEADBAND_STEPS: f32 = ${NETWORK_HEADING_DEADBAND_STEPS}.0;
`;
const networkSwimmingConfiguration = `
const NETWORK_SWIM_START_Z: f32 = ${NETWORK_SWIM_START_Z};
const NETWORK_SWIM_TAIL_Z: f32 = ${NETWORK_SWIM_TAIL_Z};
const NETWORK_SWIM_WAVE_RADIANS: f32 = ${NETWORK_SWIM_WAVE_RADIANS};
const NETWORK_SWIM_TWO_PI: f32 = ${2 * Math.PI};
`;

export const localBoidsComputeSrc = localBoidsComputeRaw;
export const boidRenderSrc = boidRenderRaw;
export const networkOrientationSrc = networkConfiguration + '\n' + networkOrientationRaw;
export const networkInterpolationSrc = networkOrientationSrc + '\n' + networkInterpolationRaw;
export const networkSwimmingSrc = networkSwimmingConfiguration + '\n' + networkSwimmingRaw;
export const networkBoidRenderSrc = networkInterpolationSrc + '\n' + networkSwimmingSrc + '\n' + networkBoidRenderRaw;
export const packetDecodeComputeSrc = networkOrientationSrc + '\n' + packetDecodeComputeRaw;
