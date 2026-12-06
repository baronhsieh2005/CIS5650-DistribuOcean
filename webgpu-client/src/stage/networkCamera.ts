import type { PacketCameraData } from '../network/cudaPacket';
import { fitCameraViewport, reconstructNetworkCamera } from './networkCameraMath';
import type { CameraViewport } from './networkCameraMath';

export class NetworkCamera {
    readonly buffer: GPUBuffer;
    readonly layout: GPUBindGroupLayout;
    readonly bindGroup: GPUBindGroup;
    private readonly uniforms = new Float32Array(24);
    private projectionAspect: number | undefined;
    private destroyed = false;

    constructor(private readonly device: GPUDevice) {
        this.buffer = device.createBuffer({
            label: 'network camera uniforms',
            size: this.uniforms.byteLength,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
        });
        try {
            this.layout = device.createBindGroupLayout({
                label: 'network camera uniform layout',
                entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
            });
            this.bindGroup = device.createBindGroup({
                label: 'network camera uniforms',
                layout: this.layout,
                entries: [{ binding: 0, resource: { buffer: this.buffer } }],
            });
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    get ready(): boolean { return this.projectionAspect !== undefined; }

    get aspectRatio(): number {
        if (this.projectionAspect === undefined) throw new Error('Network camera has not received a packet');
        return this.projectionAspect;
    }

    update(camera: PacketCameraData): void {
        if (this.destroyed) throw new Error('Network camera has been destroyed');
        const { viewProjection, right, up, aspectRatio } = reconstructNetworkCamera(camera);
        this.uniforms.set(viewProjection, 0);
        this.uniforms.set([...right, 0], 16);
        this.uniforms.set([...up, 0], 20);
        this.device.queue.writeBuffer(this.buffer, 0, this.uniforms);
        this.projectionAspect = aspectRatio;
    }

    viewport(width: number, height: number): CameraViewport {
        return fitCameraViewport(width, height, this.aspectRatio);
    }

    destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        this.buffer.destroy();
    }
}
