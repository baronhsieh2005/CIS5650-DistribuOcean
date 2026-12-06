import localBoidsComputeRaw from './boids.wgsl?raw';
import boidRenderRaw from './boids_render.wgsl?raw';
import networkInterpolationRaw from './network_interpolation.wgsl?raw';
import packetDecodeComputeRaw from './parse_packet_compute.wgsl?raw';

export const localBoidsComputeSrc = localBoidsComputeRaw;
export const boidRenderSrc = boidRenderRaw;
export const networkBoidRenderSrc = boidRenderRaw + '\n' + networkInterpolationRaw;
export const packetDecodeComputeSrc = packetDecodeComputeRaw;
