import { GUI } from 'dat.gui';
import { DEFAULT_BOIDS, MAX_BOIDS } from './config';
import { initWebGPU, configureCanvas } from './renderer';
import { LocalBoids } from './stage/boids';
import { OrbitCamera } from './stage/camera';
import { LocalRenderer } from './renderers/localRenderer';

async function main(): Promise<void> {
    const canvas = document.getElementById('mainCanvas') as HTMLCanvasElement;
    const fpsCounter = document.getElementById('fpsCounter')!;
    const boidCounter = document.getElementById('boidCounter')!;
    const device = await initWebGPU(10);
    device.addEventListener('uncapturederror', event => console.error('WebGPU:', event.error));
    const { context, format } = configureCanvas(device, canvas);

    const camera = new OrbitCamera(device, canvas);
    const boids = new LocalBoids(device);
    const stage = { camera, boids };
    const renderer = new LocalRenderer(device, context, canvas, format, stage, fpsCounter, boidCounter);

    const gui = new GUI();
    const controls = { boidCount: DEFAULT_BOIDS };
    gui.add(controls, 'boidCount', 1, MAX_BOIDS, 1).name('Boid count')
        .onFinishChange((count: number) => boids.reset(count));

    renderer.start();
}

main().catch(error => {
    console.error(error);
    const message = document.createElement('p');
    message.className = 'error';
    message.textContent = error instanceof Error ? error.message : String(error);
    document.body.appendChild(message);
});
