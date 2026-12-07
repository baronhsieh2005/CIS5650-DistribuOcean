export const DEFAULT_BOIDS = 20;
// Simulation units represented by one meter of physical XR movement.
export const XR_SIMULATION_UNITS_PER_METER = 10;
// Network geometry uses model-local +Z forward and +Y dorsal/up.
// This fixed simulation-space up is not a measurement of XR gravity.
export const NETWORK_SCENE_UP = [0, 0, 1] as const;
export const NETWORK_GEOMETRY_SCALE = 0.25;
export const NETWORK_HEADING_DEADBAND_STEPS = 4;
// Swimming deforms the shared model before the one geometry-scale application.
export const NETWORK_SWIM_FREQUENCY_HZ = 1.5;
export const NETWORK_SWIM_AMPLITUDE = 0.12;
export const NETWORK_SWIM_START_Z = 0.25;
export const NETWORK_SWIM_TAIL_Z = -1.3;
export const NETWORK_SWIM_WAVE_RADIANS = Math.PI;
export const MAX_BOIDS = 100_000;
export const MAX_SORT_SIZE = 131_072;
export const GRID_SIDE = 22;
export const GRID_CELLS = GRID_SIDE ** 3;
export const WORKGROUP_SIZE = 256;
export const SCAN_BLOCK_SIZE = WORKGROUP_SIZE * 2;
export const MAX_SCAN_BLOCK_COUNT = MAX_SORT_SIZE / SCAN_BLOCK_SIZE;

export const RADIX_PASSES = Math.ceil(Math.log2(GRID_CELLS));
