import { mat4d, vec3d } from 'wgpu-matrix';
import type { PacketCameraData, Vec3 } from '../network/cudaPacket';

export interface NetworkCameraProjection {
    viewProjection: Float32Array;
    right: Vec3;
    up: Vec3;
    aspectRatio: number;
}

const openGLToWebGPU = mat4d.create(
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0.5, 0,
    0, 0, 0.5, 1,
);

export function reconstructNetworkCamera(camera: PacketCameraData): NetworkCameraProjection {
    const inverseProjView = camera.inverseProjView;
    if (inverseProjView.length !== 16 || !inverseProjView.every(Number.isFinite)) {
        throw new RangeError('Invalid inverse projection-view matrix');
    }
    const matrix = mat4d.inverse(inverseProjView);
    if (!matrix.every(Number.isFinite)) throw new RangeError('Singular inverse projection-view matrix');

    const rightRow = vec3d.create(matrix[0], matrix[4], matrix[8]);
    const upRow = vec3d.create(matrix[1], matrix[5], matrix[9]);
    const xScale = vec3d.length(rightRow);
    const yScale = vec3d.length(upRow);
    const wScale = Math.hypot(matrix[3], matrix[7], matrix[11]);
    const aspectRatio = yScale / xScale;
    if (!(xScale > 0 && yScale > 0 && wScale > 0 && aspectRatio > 0) || !Number.isFinite(aspectRatio)) {
        throw new RangeError('Expected a perspective camera projection');
    }
    const right: Vec3 = [rightRow[0] / xScale, rightRow[1] / xScale, rightRow[2] / xScale];
    const up: Vec3 = [upRow[0] / yScale, upRow[1] / yScale, upRow[2] / yScale];
    const viewProjection = new Float32Array(mat4d.mul(openGLToWebGPU, matrix));
    if (!viewProjection.every(Number.isFinite)) throw new RangeError('Camera projection exceeds float32 range');
    return { viewProjection, right, up, aspectRatio };
}

export interface CameraViewport {
    x: number;
    y: number;
    width: number;
    height: number;
}

export function fitCameraViewport(width: number, height: number, aspectRatio: number): CameraViewport {
    if (![width, height, aspectRatio].every(value => Number.isFinite(value) && value > 0)) {
        throw new RangeError('Invalid camera viewport dimensions');
    }
    const viewportWidth = Math.min(width, height * aspectRatio);
    const viewportHeight = Math.min(height, width / aspectRatio);
    return {
        x: (width - viewportWidth) * 0.5,
        y: (height - viewportHeight) * 0.5,
        width: viewportWidth,
        height: viewportHeight,
    };
}
