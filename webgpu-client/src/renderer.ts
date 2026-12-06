export async function initWebGPU(requiredStorageBuffers = 0): Promise<GPUDevice> {
    if (!navigator.gpu) throw new Error('WebGPU unavailable on this browser');

    const adapter = await navigator.gpu.requestAdapter(
        { xrCompatible: true } as GPURequestAdapterOptions & { xrCompatible: boolean },
    );
    if (!adapter) throw new Error('No WebGPU adapter available');
    if (requiredStorageBuffers > adapter.limits.maxStorageBuffersPerShaderStage) {
        throw new Error(`Local simulation needs ${requiredStorageBuffers} storage buffers/stage; this adapter supports ${adapter.limits.maxStorageBuffersPerShaderStage}.`);
    }

    return requiredStorageBuffers === 0 ? adapter.requestDevice() : adapter.requestDevice({
        requiredLimits: { maxStorageBuffersPerShaderStage: requiredStorageBuffers },
    });
}

export function configureCanvas(device: GPUDevice, canvas: HTMLCanvasElement) {
    const context = canvas.getContext('webgpu');
    if (!context) throw new Error('Unable to obtain a WebGPU canvas context');

    const format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'opaque' });
    return { context, format };
}

export abstract class Renderer {
    private running = false;
    private frameRequestId: number | undefined;
    private previousTime: number | undefined;

    start(): void {
        if (this.running) return;
        this.running = true;
        this.previousTime = undefined;
        this.frameRequestId = requestAnimationFrame(this.onFrame);
    }

    stop(): void {
        this.running = false;
        if (this.frameRequestId !== undefined) cancelAnimationFrame(this.frameRequestId);
        this.frameRequestId = undefined;
        this.previousTime = undefined;
    }

    protected abstract draw(time: number, deltaTime: number): void;

    private onFrame = (time: number): void => {
        if (!this.running) return;
        this.frameRequestId = undefined;
        const deltaTime = this.previousTime === undefined ? 0 : time - this.previousTime;
        this.previousTime = time;
        try {
            this.draw(time, deltaTime);
        } catch (error) {
            this.stop();
            throw error;
        }
        if (this.running && this.frameRequestId === undefined) {
            this.frameRequestId = requestAnimationFrame(this.onFrame);
        }
    };
}
