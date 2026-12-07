import { NETWORK_SWIM_AMPLITUDE } from '../config';
import type { NetworkBoidBuffers } from '../renderers/networkBoidState';
import { networkSwimmingPhase } from './networkSwimming';

export interface NetworkInterpolationTiming {
    readonly completionTime: number | undefined;
    readonly interval: number;
}

export class NetworkInterpolation {
    readonly layout: GPUBindGroupLayout;
    readonly bindGroup: GPUBindGroup;

    private readonly buffer: GPUBuffer;
    private readonly uniforms = new Float32Array(4);
    private completionTime: number | undefined;
    private swimmingOrigin: number | undefined;
    private interval = 0;
    private destroyed = false;

    constructor(private readonly device: GPUDevice, boids: NetworkBoidBuffers,
        readonly enabled = true, readonly swimming = false) {
        this.buffer = device.createBuffer({
            label: 'network interpolation uniforms',
            size: this.uniforms.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        try {
            this.layout = device.createBindGroupLayout({
                label: 'network interpolation layout',
                entries: [
                    { binding: 0, visibility: GPUShaderStage.VERTEX,
                        buffer: { type: 'read-only-storage', minBindingSize: 32 } },
                    { binding: 1, visibility: GPUShaderStage.VERTEX,
                        buffer: { type: 'read-only-storage', minBindingSize: 4 } },
                    { binding: 2, visibility: GPUShaderStage.VERTEX,
                        buffer: { type: 'uniform', minBindingSize: 16 } },
                ],
            });
            this.bindGroup = this.createBindGroup(boids);
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    createBindGroup(boids: NetworkBoidBuffers): GPUBindGroup {
        if (this.destroyed) throw new Error('Network interpolation has been destroyed');
        return this.device.createBindGroup({
            label: 'network interpolation bind group',
            layout: this.layout,
            entries: [
                { binding: 0, resource: { buffer: boids.previousState } },
                { binding: 1, resource: { buffer: boids.newBoidMap } },
                { binding: 2, resource: { buffer: this.buffer } },
            ],
        });
    }

    get timing(): NetworkInterpolationTiming {
        return { completionTime: this.completionTime, interval: this.interval };
    }

    complete(time: number): void {
        if (this.destroyed) throw new Error('Network interpolation has been destroyed');
        if (!Number.isFinite(time)) throw new RangeError('Invalid interpolation completion time');
        this.interval = this.completionTime === undefined ? 0 : Math.max(0, time - this.completionTime);
        this.completionTime = time;
    }

    factor(time: number, timing: NetworkInterpolationTiming = this.timing): number {
        if (!Number.isFinite(time)) throw new RangeError('Invalid interpolation frame time');
        if (!this.enabled || timing.completionTime === undefined || timing.interval === 0) return 1;
        return Math.max(0, Math.min(1, (time - timing.completionTime) / timing.interval));
    }

    update(time: number, timing: NetworkInterpolationTiming = this.timing): void {
        if (this.destroyed) throw new Error('Network interpolation has been destroyed');
        this.uniforms[0] = this.factor(time, timing);
        this.swimmingOrigin ??= time;
        // Animation is frame-driven even when I1 is off or holds its current endpoint.
        // The existing vec4 remains one upload: I1 factor, phase, amplitude, reserved.
        this.uniforms[1] = this.swimming ? networkSwimmingPhase(time, this.swimmingOrigin) : 0;
        this.uniforms[2] = this.swimming ? NETWORK_SWIM_AMPLITUDE : 0;
        this.device.queue.writeBuffer(this.buffer, 0, this.uniforms);
    }

    destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        this.completionTime = undefined;
        this.swimmingOrigin = undefined;
        this.interval = 0;
        this.buffer.destroy();
    }
}
