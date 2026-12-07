import waterShader from '../shaders/water_overlay.wgsl?raw';

export class WaterRenderer {
    private readonly uniforms: GPUBuffer;
    private readonly bindGroup: GPUBindGroup;
    private readonly pipeline: GPURenderPipeline;
    private startTime: number | undefined;

    constructor(private readonly device: GPUDevice, format: GPUTextureFormat) {
        this.uniforms = device.createBuffer({
            label: 'water time', size: 32,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const module = device.createShaderModule({ label: 'water overlay', code: waterShader });
        this.pipeline = device.createRenderPipeline({
            label: 'water overlay', layout: 'auto',
            vertex: { module, entryPoint: 'waterVertex' },
            fragment: { module, entryPoint: 'waterFragment', targets: [{
                format,
                blend: {
                    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' },
                },
            }] },
            primitive: { topology: 'triangle-list' },
            depthStencil: { format: 'depth24plus', depthWriteEnabled: false, depthCompare: 'always' },
        });
        this.bindGroup = device.createBindGroup({ layout: this.pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: this.uniforms } }] });
    }

    update(time: number): void {
        this.startTime ??= time;
        this.device.queue.writeBuffer(this.uniforms, 0, new Float32Array([(time - this.startTime) / 1000]));
    }

    draw(pass: GPURenderPassEncoder): void {
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, this.bindGroup);
        pass.draw(3);
    }

    destroy(): void { this.uniforms.destroy(); }
}
