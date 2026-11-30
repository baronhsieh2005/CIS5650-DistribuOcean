import { Renderer } from '../renderer';
import type { NetworkStage } from '../stage/networkStage';
import { BoidRenderer } from './boidRenderer';

export class NetworkRenderer extends Renderer {
    private readonly boidRenderer: BoidRenderer;
    private framePending = false;
    private disposed = false;
    private frames = 0;
    private measurementStart: number | undefined;

    constructor(private readonly device: GPUDevice, context: GPUCanvasContext,
        private readonly canvas: HTMLCanvasElement, format: GPUTextureFormat,
        private readonly stage: NetworkStage, private readonly renderRate: HTMLElement,
        private readonly onFailure: (error: unknown) => void,
        private readonly onFrameEvent?: (event: 'submit' | 'complete', time: number) => void) {
        super();
        this.boidRenderer = new BoidRenderer(device, context, canvas, stage.camera, format);
    }

    dispose(): void {
        if (this.disposed) return;
        this.disposed = true;
        this.stop();
        this.boidRenderer.destroy();
    }

    protected override draw(time: number): void {
        if (this.disposed) return;
        try {
            if (this.stage.renderable && !this.framePending && this.resizeCanvas()) {
                const viewport = this.stage.camera.viewport(this.canvas.width, this.canvas.height);
                const encoder = this.device.createCommandEncoder({ label: 'network boid frame' });
                this.boidRenderer.draw(encoder, this.stage.boids.nextState, this.stage.slotCapacity, viewport);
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
