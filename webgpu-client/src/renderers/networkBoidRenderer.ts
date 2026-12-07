import { networkBoidRenderSrc } from '../shaders/shaders';
import type { CameraViewport } from '../stage/networkCameraMath';
import { createNetworkBoidProxy, NETWORK_BOID_VERTEX_STRIDE } from './networkBoidGeometry';
import type { NetworkBoidGeometryInput } from './networkBoidGeometry';

interface CameraBindings {
    readonly layout: GPUBindGroupLayout;
    readonly bindGroup: GPUBindGroup;
}

interface MeshDraw {
    readonly pipeline: GPURenderPipeline;
    readonly vertexBuffer: GPUBuffer;
    readonly indexBuffer: GPUBuffer;
    readonly indexFormat: GPUIndexFormat;
    readonly indexCount: number;
}

export class NetworkBoidRenderer {
    private readonly meshes: MeshDraw[] = [];
    private readonly slotStep: number;
    private readonly buffers: GPUBuffer[] = [];
    private depthTexture: GPUTexture | undefined;
    private depthWidth = 0;
    private depthHeight = 0;
    private destroyed = false;

    constructor(private readonly device: GPUDevice, private readonly context: GPUCanvasContext,
        private readonly canvas: HTMLCanvasElement, private readonly camera: CameraBindings,
        format: GPUTextureFormat, private readonly network: CameraBindings,
        geometry: NetworkBoidGeometryInput = createNetworkBoidProxy()) {
        const grouped = 'meshes' in geometry;
        const meshes = grouped ? geometry.meshes : [geometry];
        if (grouped && meshes.length !== 4) throw new RangeError('A network boid mesh group must contain four meshes');
        this.slotStep = meshes.length;
        // Validate every mesh before allocating any resources for the group.
        if (meshes.some(mesh => mesh.vertices.length === 0 || mesh.vertices.length % 9 !== 0 ||
            mesh.vertices.some((value, index) => !Number.isFinite(value) ||
                index % 9 >= 6 && (value < 0 || value > 1)) ||
            mesh.indices.length === 0 || mesh.indices.length % 3 !== 0 ||
            mesh.indices.some(index => index >= mesh.vertices.length / 9))) {
            throw new RangeError('Invalid indexed network boid geometry');
        }
        const encodeColor = format === 'rgba8unorm' || format === 'bgra8unorm';
        // This unlit path uploads each immutable mesh once. An -srgb attachment encodes
        // linear output itself; 8-bit unorm targets need display-encoded colors.
        // Floating-point XR targets receive the original linear colors.
        // Converting here avoids a color-space operation per vertex or fragment per frame.
        const allocate = (label: string, size: number, usage: GPUBufferUsageFlags): GPUBuffer => {
            const buffer = device.createBuffer({ label, size, usage });
            this.buffers.push(buffer);
            return buffer;
        };
        try {
            const module = device.createShaderModule({ label: 'network world-space boid shader', code: networkBoidRenderSrc });
            const layout = device.createPipelineLayout({ bindGroupLayouts: [camera.layout, network.layout] });
            for (let slotOffset = 0; slotOffset < meshes.length; ++slotOffset) {
                const mesh = meshes[slotOffset];
                const vertices = encodeColor ? mesh.vertices.slice() : mesh.vertices;
                if (encodeColor) {
                    for (let offset = 6; offset < vertices.length; offset += 9) {
                        for (let channel = 0; channel < 3; ++channel) {
                            const value = vertices[offset + channel];
                            vertices[offset + channel] = value <= 0.0031308 ? value * 12.92 : 1.055 * value ** (1 / 2.4) - 0.055;
                        }
                    }
                }
                let indices = mesh.indices;
                if (indices.byteLength % 4 !== 0) {
                    const padded = new Uint16Array(indices.length + 1);
                    padded.set(indices);
                    indices = padded;
                }
                const pipeline = device.createRenderPipeline({
                    label: 'network indexed instanced boids',
                    layout,
                    vertex: { module, entryPoint: 'networkVertex',
                        constants: { NETWORK_SLOT_STEP: this.slotStep, NETWORK_SLOT_OFFSET: slotOffset }, buffers: [
                        { arrayStride: 32 * this.slotStep, stepMode: 'instance', attributes: [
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
                const vertexBuffer = allocate('network shared boid vertices', vertices.byteLength,
                    GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST);
                const indexBuffer = allocate('network shared boid indices', indices.byteLength,
                    GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST);
                device.queue.writeBuffer(vertexBuffer, 0, vertices);
                device.queue.writeBuffer(indexBuffer, 0, indices);
                this.meshes.push({ pipeline, vertexBuffer, indexBuffer,
                    indexFormat: mesh.indices instanceof Uint16Array ? 'uint16' : 'uint32', indexCount: mesh.indices.length });
            }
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
        for (let slotOffset = 0; slotOffset < this.meshes.length; ++slotOffset) {
            // A short O3 prefix may have no slot for this species. Skip before
            // binding its offset, which can be outside a tightly sized buffer.
            if (this.slotStep > 1 && count <= slotOffset) continue;
            const mesh = this.meshes[slotOffset];
            const instances = Math.ceil((count - slotOffset) / this.slotStep);
            pass.setPipeline(mesh.pipeline);
            pass.setBindGroup(0, cameraBindGroup);
            pass.setBindGroup(1, networkBindGroup);
            if (this.slotStep === 1) pass.setVertexBuffer(0, instanceBuffer);
            else pass.setVertexBuffer(0, instanceBuffer, 32 * slotOffset);
            pass.setVertexBuffer(1, mesh.vertexBuffer);
            pass.setIndexBuffer(mesh.indexBuffer, mesh.indexFormat);
            // firstInstance stays zero: the shader maps this draw's local index
            // back to the packet slot used by previousState and newBoidMap.
            pass.drawIndexed(mesh.indexCount, instances);
        }
    }
}
