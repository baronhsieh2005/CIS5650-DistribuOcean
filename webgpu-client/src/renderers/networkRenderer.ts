import { mat4 } from 'wgpu-matrix';
import { XR_SIMULATION_UNITS_PER_METER } from '../config';
import type { TrackingView } from '../webxr/startup';
import { Renderer } from '../renderer';
import type { NetworkDrawState, NetworkPresentationGeneration, NetworkStage } from '../stage/networkStage';
import { NetworkBoidRenderer } from './networkBoidRenderer';
import type { NetworkBoidGeometryInput } from './networkBoidGeometry';
import { WaterRenderer } from './waterRenderer';

export class NetworkRenderer extends Renderer {
    private readonly boidRenderer: NetworkBoidRenderer;
    private readonly waterRenderer: WaterRenderer;
    private readonly xrCameras: Array<{ buffer: GPUBuffer; bindGroup: GPUBindGroup }> = [];
    private framePending = false;
    private disposed = false;
    private frames = 0;
    private measurementStart: number | undefined;
    private framePresentation: NetworkPresentationGeneration | undefined;

    constructor(private readonly device: GPUDevice, context: GPUCanvasContext,
        private readonly canvas: HTMLCanvasElement, format: GPUTextureFormat,
        private readonly stage: NetworkStage, private readonly renderRate: HTMLElement,
        private readonly onFailure: (error: unknown) => void,
        private readonly onFrameEvent?: (event: 'submit' | 'complete', time: number) => void,
        geometry?: NetworkBoidGeometryInput) {
        super();
        this.boidRenderer = new NetworkBoidRenderer(device, context, canvas, stage.camera, format, stage.interpolation, geometry);
        try {
            this.waterRenderer = new WaterRenderer(device, format);
        } catch (error) {
            this.boidRenderer.destroy();
            throw error;
        }
    }

    prepareFrame(time: number): NetworkDrawState {
        // Borrow one generation until this synchronous frame has been encoded and submitted.
        // Keeping it across an await would break the retired bank's queue-order guarantee.
        if (!this.disposed) this.waterRenderer.update(time);
        this.framePresentation = this.disposed ? undefined : this.stage.presentation;
        if (this.framePresentation) this.stage.interpolation.update(time, this.framePresentation.timing);
        return this.disposed ? { ...this.stage.drawState, status: 'disposed' } : this.stage.drawState;
    }

    drawXR(pass: GPURenderPassEncoder, view: TrackingView, index: number, gravityView: TrackingView | undefined, aspect: number): boolean {
        const presentation = this.framePresentation;
        if (!this.disposed) this.waterRenderer.draw(pass, index, view, gravityView, aspect);
        if (this.disposed || !this.stage.renderable || !presentation || presentation.drawBound === 0) return false;
        let camera = this.xrCameras[index];
        if (!camera) {
            const buffer = this.device.createBuffer({ label: 'XR camera uniforms', size: 96,
                usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
            camera = { buffer, bindGroup: this.device.createBindGroup({
                layout: this.stage.camera.layout, entries: [{ binding: 0, resource: { buffer } }],
            }) };
            this.xrCameras[index] = camera;
        }
        const uniforms = new Float32Array(24);
        const metersPerSimulationUnit = 1 / XR_SIMULATION_UNITS_PER_METER;
        const simulationToXR = mat4.scaling([metersPerSimulationUnit, metersPerSimulationUnit, metersPerSimulationUnit]);
        uniforms.set(mat4.multiply(mat4.multiply(view.projectionMatrix, view.transform.inverse.matrix), simulationToXR), 0);
        uniforms.set(view.transform.matrix.subarray(0, 3), 16);
        uniforms.set(view.transform.matrix.subarray(4, 7), 20);
        this.device.queue.writeBuffer(camera.buffer, 0, uniforms);
        this.boidRenderer.drawBoids(pass, presentation.boids.nextState, presentation.drawBound,
            camera.bindGroup, presentation.interpolationBindGroup);
        return true;
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.stop();
        this.framePresentation = undefined;
        this.boidRenderer.destroy();
        this.waterRenderer.destroy();
        this.stage.dispose();
        for (const camera of this.xrCameras) camera?.buffer.destroy();
        this.xrCameras.length = 0;
    }

    protected override draw(time: number): void {
        if (this.disposed) return;
        try {
            if (this.stage.renderable && !this.framePending && this.resizeCanvas()) {
                this.prepareFrame(performance.now());
                const presentation = this.framePresentation!;
                const viewport = presentation.camera.viewport(this.canvas.width, this.canvas.height);
                const encoder = this.device.createCommandEncoder({ label: 'network boid frame' });
                this.boidRenderer.draw(encoder, presentation.boids.nextState, presentation.drawBound, viewport,
                    presentation.camera.bindGroup, presentation.interpolationBindGroup);
                this.device.queue.submit([encoder.finish()]);
                this.framePending = true;
                this.onFrameEvent?.('submit', performance.now());
                void this.device.queue.onSubmittedWorkDone().then(() => {
                    this.framePending = false;
                    if (!this.disposed) this.onFrameEvent?.('complete', performance.now());
                }, error => this.fail(error));
                ++this.frames;
            }

            if (this.measurementStart === undefined) this.measurementStart = time;
            const elapsed = time - this.measurementStart;
            if (elapsed >= 500) {
                this.renderRate.textContent = `${(this.frames * 1000 / elapsed).toFixed(1)} FPS (submitted)`;
                this.frames = 0;
                this.measurementStart = time;
            }
        } catch (error) {
            this.fail(error);
        }
    }

    private resizeCanvas(): boolean {
        const width = this.canvas.clientWidth;
        const height = this.canvas.clientHeight;
        if (width <= 0 || height <= 0) return false;
        const limit = this.device.limits.maxTextureDimension2D;
        const scale = Math.min(window.devicePixelRatio || 1, 2, limit / width, limit / height);
        const pixelWidth = Math.max(1, Math.min(limit, Math.round(width * scale)));
        const pixelHeight = Math.max(1, Math.min(limit, Math.round(height * scale)));
        if (this.canvas.width !== pixelWidth) this.canvas.width = pixelWidth;
        if (this.canvas.height !== pixelHeight) this.canvas.height = pixelHeight;
        return true;
    }

    private fail(error: unknown): void {
        if (this.disposed) return;
        this.dispose();
        this.onFailure(error);
    }
}
