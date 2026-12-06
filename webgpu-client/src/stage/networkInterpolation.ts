import type { NetworkBoidState } from '../renderers/networkBoidState';

export class NetworkInterpolation {
    readonly layout: GPUBindGroupLayout;
    readonly bindGroup: GPUBindGroup;

    private readonly buffer: GPUBuffer;
    private readonly uniforms = new Float32Array(4);
    private completionTime: number | undefined;
    private interval = 0;
    private destroyed = false;

    constructor(private readonly device: GPUDevice, boids: NetworkBoidState,
        readonly enabled = true) {
        this.buffer = device.createBuffer({
            label: 'network interpolation uniforms',
            size: this.uniforms.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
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
        this.bindGroup = device.createBindGroup({
            label: 'network interpolation bind group',
            layout: this.layout,
            entries: [
                { binding: 0, resource: { buffer: boids.previousState } },
                { binding: 1, resource: { buffer: boids.newBoidMap } },
                { binding: 2, resource: { buffer: this.buffer } },
            ],
        });
    }

    complete(time: number): void {
        if (this.destroyed) throw new Error('Network interpolation has been destroyed');
        if (!Number.isFinite(time)) throw new RangeError('Invalid interpolation completion time');
        this.interval = this.completionTime === undefined ? 0 : Math.max(0, time - this.completionTime);
        this.completionTime = time;
    }

    factor(time: number): number {
        if (!Number.isFinite(time)) throw new RangeError('Invalid interpolation frame time');
        if (!this.enabled || this.completionTime === undefined || this.interval === 0) return 1;
        return Math.max(0, Math.min(1, (time - this.completionTime) / this.interval));
    }

    update(time: number): void {
        if (this.destroyed) throw new Error('Network interpolation has been destroyed');
        this.uniforms[0] = this.factor(time);
        this.device.queue.writeBuffer(this.buffer, 0, this.uniforms);
    }

    destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        this.completionTime = undefined;
        this.interval = 0;
        this.buffer.destroy();
    }
}
