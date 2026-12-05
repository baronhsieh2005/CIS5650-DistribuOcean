import type { CameraPose } from '../network/sessionWire';
import type { NetworkClient } from '../network/networkClient';
import { XR_SIMULATION_UNITS_PER_METER } from '../config';

export type TrackingView = {
    projectionMatrix: Float32Array;
    transform: { matrix: Float32Array; inverse: { matrix: Float32Array } };
};
type TrackingPose = CameraPose & {
    views: readonly TrackingView[];
    emulatedPosition: boolean;
};
type TrackingSpace = { getOffsetReferenceSpace(transform: TrackingPose['transform']): TrackingSpace };
type TrackingFrame = { getViewerPose(space: TrackingSpace): TrackingPose | null };
type TrackingSession = {
    requestReferenceSpace(type: 'local'): Promise<TrackingSpace>;
    requestAnimationFrame(callback: (time: number, frame: TrackingFrame) => void): number;
    addEventListener(type: 'end', callback: () => void): void;
    updateRenderState(state: { layers: unknown[] }): void;
    end(): Promise<void>;
};
type XRNavigator = Navigator & { xr?: { requestSession(mode: 'immersive-ar', options: { requiredFeatures: string[] }): Promise<TrackingSession> } };

declare const XRGPUBinding: new (session: TrackingSession, device: GPUDevice) => {
    getPreferredColorFormat(): GPUTextureFormat;
    createProjectionLayer(options: { colorFormat: GPUTextureFormat; depthStencilFormat: GPUTextureFormat }): unknown;
    getViewSubImage(layer: unknown, view: TrackingView): { colorTexture: GPUTexture; depthStencilTexture: GPUTexture; getViewDescriptor(): GPUTextureViewDescriptor; viewport: { x: number; y: number; width: number; height: number } };
};

let device: GPUDevice | undefined;
let drawXR: ((pass: GPURenderPassEncoder, view: TrackingView, index: number) => void) | undefined;
let startXR: (() => void) | undefined;
let xrFormat: GPUTextureFormat | undefined;

export function linkXRRenderer(draw: (pass: GPURenderPassEncoder, view: TrackingView, index: number) => void): void { drawXR = draw; }
export function startXRRendering(): void { startXR?.(); }
export function getXRColorFormat(): GPUTextureFormat { if (!xrFormat) throw new Error("XR layer not ready"); return xrFormat; }
export async function endXR(): Promise<void> { active = false; if (session) await session.end(); session = undefined; initialSpace = undefined; }
let active: Boolean = false;
let session: TrackingSession | undefined;
let localSpace: TrackingSpace | undefined;
let initialSpace: TrackingSpace | undefined;
let client: NetworkClient | undefined;

export function webxrLinkClient(networkClient: NetworkClient | undefined): void {
    client = networkClient;
}

export async function webxrLinkDevice(dev: GPUDevice) {
    device = dev;

    if (active) {
        await doDeviceInit();
    }
}

// Called directly from Connect to preserve transient user activation.
export async function webxrStartup(): Promise<void> {
    const xr = (navigator as XRNavigator).xr;
    if (!xr) {
        console.info('WebXR unavailable; continuing with canvas rendering');
        return;
    }
    session = await xr.requestSession('immersive-ar', { requiredFeatures: ['webgpu'] });
    localSpace = await session.requestReferenceSpace('local');
    active = true;

    if (device) {
        await doDeviceInit();
    }

}

async function doDeviceInit() {
    const binding = new XRGPUBinding(session!, device!);

    const colorFormat = binding.getPreferredColorFormat();
    xrFormat = colorFormat;
    const depthStencilFormat = 'depth24plus';
    let lastLog = 0;

    const layer = binding.createProjectionLayer({
        colorFormat,
        depthStencilFormat,
    });

    session?.updateRenderState({
        layers: [layer],
    });

    session?.addEventListener('end', () => { active = false; initialSpace = undefined; });
    const onXRFrame = (time: number, frame: TrackingFrame): void => {
        if (!active) return;
        session?.requestAnimationFrame(onXRFrame);

        if (!initialSpace) {
            const initialPose = frame.getViewerPose(localSpace!);
            if (!initialPose) return;
            initialSpace = localSpace?.getOffsetReferenceSpace(initialPose.transform);
            console.info('AR tracking origin established');
        }

        const pose = frame.getViewerPose(initialSpace!);
        if (!pose) return;

        if (time - lastLog >= 50) {
            lastLog = time;
            const { position, orientation } = pose.transform;
            /*console.log('WebXR relative pose', {
                position: [position.x, position.y, position.z],
                quaternion: [orientation.x, orientation.y, orientation.z, orientation.w],
                emulatedPosition: pose.emulatedPosition,
            });*/

            client?.sendCameraPose({ transform: {
                position: {
                    x: position.x * XR_SIMULATION_UNITS_PER_METER,
                    y: position.y * XR_SIMULATION_UNITS_PER_METER,
                    z: position.z * XR_SIMULATION_UNITS_PER_METER,
                },
                orientation,
            } });
        }

        const encoder = device?.createCommandEncoder();
        for (const [index, view] of pose.views.entries()) {
            const subImage = binding.getViewSubImage(layer, view);

            const pass = encoder?.beginRenderPass({
                colorAttachments: [{
                    view: subImage.colorTexture.createView(subImage.getViewDescriptor()),
                    clearValue: { r:0, g:0, b:0, a:0 },
                    loadOp: 'clear',
                    storeOp: 'store'
                }],
                depthStencilAttachment: {
                    view: subImage.depthStencilTexture.createView(
                        subImage.getViewDescriptor()
                    ),
                    depthClearValue: 1,
                    depthLoadOp: 'clear',
                    depthStoreOp: 'store',
                },
            });

            const viewport = subImage.viewport;
            pass?.setViewport(
                viewport.x, viewport.y,
                viewport.width, viewport.height,
                0, 1
            );

            if (pass) drawXR?.(pass, view, index);

            pass?.end();
        }

        if (encoder) {
            device?.queue.submit([encoder.finish()]);
        }
    };

    startXR = () => { session?.requestAnimationFrame(onXRFrame); };
}
