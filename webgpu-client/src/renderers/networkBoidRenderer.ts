import { networkBoidRenderSrc } from '../shaders/shaders';
import type { CameraViewport } from '../stage/networkCameraMath';
import { createNetworkBoidProxy, NETWORK_BOID_VERTEX_STRIDE } from './networkBoidGeometry';
import type { NetworkBoidGeometry } from './networkBoidGeometry';

interface CameraBindings {
    readonly layout: GPUBindGroupLayout;
    readonly bindGroup: GPUBindGroup;
}

export class NetworkBoidRenderer {
    private readonly pipeline: GPURenderPipeline;
    private readonly vertexBuffer: GPUBuffer;
    private readonly indexBuffer: GPUBuffer;
    private readonly indexFormat: GPUIndexFormat;
    private readonly indexCount: number;
    private readonly buffers: GPUBuffer[] = [];
    private depthTexture: GPUTexture | undefined;
    private depthWidth = 0;
    private depthHeight = 0;
    private destroyed = false;

    constructor(private readonly device: GPUDevice, private readonly context: GPUCanvasContext,
        private readonly canvas: HTMLCanvasElement, private readonly camera: CameraBindings,
        format: GPUTextureFormat, private readonly network: CameraBindings,
        geometry: NetworkBoidGeometry = createNetworkBoidProxy()) {
        if (geometry.vertices.length === 0 || geometry.vertices.length % 9 !== 0 ||
            geometry.vertices.some((value, index) => !Number.isFinite(value) ||
                index % 9 >= 6 && (value < 0 || value > 1)) ||
            geometry.indices.length === 0 || geometry.indices.length % 3 !== 0 ||
            geometry.indices.some(index => index >= geometry.vertices.length / 9)) {
            throw new RangeError('Invalid indexed network boid geometry');
        }
        const encodeColor = format === 'rgba8unorm' || format === 'bgra8unorm';
        // This unlit path has one immutable mesh upload. An -srgb attachment encodes
        // linear output itself; 8-bit unorm targets need display-encoded colors.
        // Floating-point XR targets receive the original linear colors.
        // Converting here avoids a color-space operation per vertex or fragment per frame.
        const vertices = encodeColor ? geometry.vertices.slice() : geometry.vertices;
        if (encodeColor) {
            for (let offset = 6; offset < vertices.length; offset += 9) {
                for (let channel = 0; channel < 3; ++channel) {
                    const value = vertices[offset + channel];
                    vertices[offset + channel] = value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;
                }
            }
        }
        this.indexFormat = geometry.indices instanceof Uint16Array ? 'uint16' : 'uint32';
        this.indexCount = geometry.indices.length;
        let indices = geometry.indices;
        if (indices.byteLength % 4 !== 0) {
            const padded = new Uint16Array(indices.length + 1);
            padded.set(indices);
            indices = padded;
        }
        const allocate = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
            const buffer = device.createBuffer({ label, size, usage });
            this.buffers.push(buffer);
            return buffer;
        };
        try {
            const module = device.createShaderModule({ label: 'network world-space boid shader', code: networkBoidRenderSrc });
            this.pipeline = device.createRenderPipeline({
                label: 'network indexed instanced boids',
                layout: device.createPipelineLayout({ bindGroupLayouts: [camera.layout, network.layout] }),
                vertex: { module, entryPoint: 'networkVertex', buffers: [
                    { arrayStride: 32, stepMode: 'instance', attributes: [
                        { shaderLocation: 0, offset: 0, format: 'float32x4' },
                        { shaderLocation: 1, offset: 16, format: 'float32x4' },
                    ] },
                    { arrayStride: NETWORK_BOID_VERTEX_STRIDE, stepMode: 'vertex', attributes: [
                        { shaderLocation: 2, offset: 0, format: 'float32x3' },
                        { shaderLocation: 3, offset: 12, format: 'float32x3' },
                        { shaderLocation: 4, offset: 24, format: 'float32x3' },
                    ] },
                ] },
                fragment: { module, entryPoint: 'fragment', targets: [{ format }] },
                primitive: { topology: 'triangle-list', cullMode: 'none' },
                depthStencil: { format: 'depth24plus', depthWriteEnabled: true, depthCompare: 'less' },
            });
            this.vertexBuffer = allocate('network shared boid vertices', vertices.byteLength,
                GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
            this.indexBuffer = allocate('network shared boid indices', indices.byteLength,
                GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
            device.queue.writeBuffer(this.vertexBuffer, 0, vertices);
            device.queue.writeBuffer(this.indexBuffer, 0, indices);
        } catch (error) {
            this.destroy();
            throw error;
        }
    }

    private getDepthView(): GPUTextureView {
        if (!this.depthTexture || this.depthWidth !== this.canvas.width || this.depthHeight !== this.canvas.height) {
            this.depthTexture?.destroy();
            this.depthWidth = this.canvas.width;
            this.depthHeight = this.canvas.height;
            this.depthTexture = this.device.createTexture({ label: 'network boids depth',
                size: [this.depthWidth, this.depthHeight], format: 'depth24plus',
                usage: GPUTextureUsage.RENDER_ATTACHMENT });
        }
        return this.depthTexture.createView();
    }

    destroy(): void {
        if (this.destroyed) return;
        this.destroyed = true;
        this.depthTexture?.destroy();
        this.depthTexture = undefined;
        for (const buffer of this.buffers) buffer.destroy();
    }

    draw(encoder: GPUCommandEncoder, instanceBuffer: GPUBuffer, count: number, viewport?: CameraViewport,
        cameraBindGroup = this.camera.bindGroup, networkBindGroup = this.network.bindGroup): void {
        if (this.destroyed) throw new Error('Network boid renderer has been destroyed');
        const pass = encoder.beginRenderPass({ label: 'network boids draw',
            colorAttachments: [{ view: this.context.getCurrentTexture().createView(),
                clearValue: { r: 0.018, g: 0.03, b: 0.052, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
            depthStencilAttachment: { view: this.getDepthView(), depthClearValue: 1,
                depthLoadOp: 'clear', depthStoreOp: 'store' },
        });
        if (viewport) pass.setViewport(viewport.x, viewport.y, viewport.width, viewport.height, 0, 1);
        this.drawBoids(pass, instanceBuffer, count, cameraBindGroup, networkBindGroup);
        pass.end();
    }

    drawBoids(pass: GPURenderPassEncoder, instanceBuffer: GPUBuffer, count: number,
        cameraBindGroup = this.camera.bindGroup, networkBindGroup = this.network.bindGroup): void {
        if (this.destroyed) throw new Error('Network boid renderer has been destroyed');
        pass.setPipeline(this.pipeline);
        pass.setBindGroup(0, cameraBindGroup);
        pass.setBindGroup(1, networkBindGroup);
        pass.setVertexBuffer(0, instanceBuffer);
        pass.setVertexBuffer(1, this.vertexBuffer);
        pass.setIndexBuffer(this.indexBuffer, this.indexFormat);
        pass.drawIndexed(this.indexCount, count);
    }
}
