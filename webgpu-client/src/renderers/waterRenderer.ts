import waterShader from '../shaders/water_overlay.wgsl?raw';
import { mat4 } from 'wgpu-matrix';
import type { TrackingView } from '../webxr/startup';

export class WaterRenderer {
    private readonly views: Array<{ uniforms: GPUBuffer; bindGroup: GPUBindGroup; previousYaw: number | null; continuousYaw: number }> = [];
    private readonly pipeline: GPURenderPipeline;
    private startTime: number | undefined;
    private elapsedSeconds = 0;

    constructor(private readonly device: GPUDevice, format: GPUTextureFormat) {
        const module = device.createShaderModule({ label: 'water overlay', code: waterShader });
        this.pipeline = device.createRenderPipeline({
            label: 'water overlay', layout: 'auto',
            vertex: { module, entryPoint: 'waterVertex' },
            fragment: { module, entryPoint: 'fragmentMain', targets: [{
                format,
                blend: {
                    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                },
            }] },
            primitive: { topology: 'triangle-list' },
            depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
        });
    }

    update(time: number): void {
        this.startTime ??= time;
        this.elapsedSeconds = (time - this.startTime) / 1000;
    }

    draw(pass: GPURenderPassEncoder, index: number, camera: TrackingView, gravityCamera: TrackingView | undefined, aspect: number): void {
        let view = this.views[index];
        if (!view) {
            const uniforms = this.device.createBuffer({ label: 'water uniforms', size: 160,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            view = { uniforms, bindGroup: this.device.createBindGroup({
                layout: this.pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniforms } }],
            }), previousYaw: null, continuousYaw: 0 };
            this.views[index] = view;
        }
        const gravityMatrix = gravityCamera?.transform.matrix;
        if (gravityMatrix && Math.hypot(gravityMatrix[8], gravityMatrix[10]) >= 0.001) {
            const yaw = Math.atan2(-gravityMatrix[8], gravityMatrix[10]);
            if (view.previousYaw !== null) {
                let delta = yaw - view.previousYaw;
                if (delta > Math.PI) delta -= 2 * Math.PI;
                if (delta < -Math.PI) delta += 2 * Math.PI;
                view.continuousYaw += delta;
            }
            view.previousYaw = yaw;
        }
        
        const data = new Float32Array(40);
        data.set(mat4.inverse(camera.projectionMatrix), 0);
        data.set(camera.transform.matrix, 16);
        data.set(camera.transform.matrix.subarray(12, 15), 32);
        data[35] = this.elapsedSeconds;
        data[36] = gravityMatrix ? -gravityMatrix[9] : 0;
        data[37] = view.continuousYaw;
        data[38] = aspect;
        this.device.queue.writeBuffer(view.uniforms, 0, data);
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, view.bindGroup);
        pass.draw(3);
    }

    destroy(): void { for (const view of this.views) view?.uniforms.destroy(); this.views.length = 0; }
}
