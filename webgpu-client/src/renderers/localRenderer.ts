import { Renderer } from '../renderer';
import type { LocalStage } from '../stage/stage';
import { BoidRenderer } from './boidRenderer';

export class LocalRenderer extends Renderer {
    private readonly boidRenderer: BoidRenderer;
    private frames = 0;
    private measurementStart: number | undefined;

    constructor(private readonly device: GPUDevice, context: GPUCanvasContext,
        canvas: HTMLCanvasElement, format: GPUTextureFormat, private readonly stage: LocalStage,
        private readonly fpsCounter: HTMLElement, private readonly boidCounter: HTMLElement) {
        super();
        this.boidRenderer = new BoidRenderer(device, context, canvas, stage.camera, format);
    }

    protected override draw(time: number): void {
        this.stage.camera.resize();
        const encoder = this.device.createCommandEncoder({ label: 'boid frame' });
        const output = this.stage.boids.simulate(encoder);
        this.boidRenderer.draw(encoder, output, this.stage.boids.boidCount);
        this.device.queue.submit([encoder.finish()]);

        if (this.measurementStart === undefined) this.measurementStart = time;
        ++this.frames;
        const elapsed = time - this.measurementStart;
        if (elapsed >= 500) {
            this.fpsCounter.textContent = `${(this.frames * 1000 / elapsed).toFixed(1)} FPS`;
            this.boidCounter.textContent = `${this.stage.boids.boidCount.toLocaleString()} boids`;
            this.frames = 0;
            this.measurementStart = time;
        }
    }
}
