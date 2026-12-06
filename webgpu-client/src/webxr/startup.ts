import type { CameraPose } from '../network/sessionWire';
import type { NetworkClient } from '../network/networkClient';
import { XR_SIMULATION_UNITS_PER_METER } from '../config';
import type { XRFrameStats, XRVisibility } from '../diagnostics/networkDiagnostics';
import type { NetworkDrawState } from '../stage/networkStage';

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
    readonly visibilityState: XRVisibility;
    requestReferenceSpace(type: 'local'): Promise<TrackingSpace>;
    requestAnimationFrame(callback: (time: number, frame: TrackingFrame) => void): number;
    addEventListener(type: 'end' | 'visibilitychange', callback: () => void): void;
    updateRenderState(state: { layers: unknown[] }): void;
    end(): Promise<void>;
};
type XRNavigator = Navigator & { xr?: { requestSession(mode: 'immersive-ar', options: { requiredFeatures: string[] }): Promise<TrackingSession> } };

declare const XRGPUBinding: new (session: TrackingSession, device: GPUDevice) => {
    getPreferredColorFormat(): GPUTextureFormat;
    createProjectionLayer(options: { colorFormat: GPUTextureFormat; depthStencilFormat: GPUTextureFormat }): unknown;
    getViewSubImage(layer: unknown, view: TrackingView): { colorTexture: GPUTexture; depthStencilTexture: GPUTexture; getViewDescriptor(): GPUTextureViewDescriptor; viewport: { x: number; y: number; width: number; height: number } };
};

export type XRDiagnosticEvent = {
    type: 'session-acquired' | 'reference-space-acquired' | 'layer-configured' | 'animation-requested' |
        'callback-entered' | 'tracked-pose' | 'untracked-pose';
    time: number;
} | {
    type: 'frame-submitted';
    time: number;
    viewCount: number;
    drawnViews: number;
    drawState?: NetworkDrawState;
};

export interface XRSessionCallbacks {
    onFrame?: (time: number, frame: XRFrameStats) => void;
    onFrameEvent?: (event: 'submit' | 'complete', time: number) => void;
    onVisibility?: (state: XRVisibility, time: number) => void;
    onEnded?: () => void;
    onFailure?: (error: unknown) => void;
    onDiagnostic?: (event: XRDiagnosticEvent) => void;
}

let device: GPUDevice | undefined;
let drawXR: ((pass: GPURenderPassEncoder, view: TrackingView, index: number) => boolean) | undefined;
let prepareXR: ((time: number) => NetworkDrawState | void) | undefined;
let startXR: (() => void) | undefined;
let xrFormat: GPUTextureFormat | undefined;

export function linkXRRenderer(draw: (pass: GPURenderPassEncoder, view: TrackingView, index: number) => boolean,
    prepareFrame?: (time: number) => NetworkDrawState | void): void {
    drawXR = draw;
    prepareXR = prepareFrame;
}
export function startXRRendering(): void {
    if (!active || !startXR) throw new Error('XR layer not ready');
    if (running) return;
    running = true;
    startXR();
    observeXR({ type: 'animation-requested', time: performance.now() });
}
export function getXRColorFormat(): GPUTextureFormat { if (!xrFormat) throw new Error("XR layer not ready"); return xrFormat; }
export function endXR(): Promise<void> {
    const closing = session;
    clearXR();
    if (!closing) return ending ?? Promise.resolve();
    const pending = Promise.resolve().then(() => closing.end());
    ending = pending;
    void pending.finally(() => {
        if (ending === pending) ending = undefined;
    }).catch(() => {});
    return pending;
}
let active = false;
let running = false;
let starting = false;
let generation = 0;
let callbacks: XRSessionCallbacks = {};
let ending: Promise<void> | undefined;
let session: TrackingSession | undefined;
let localSpace: TrackingSpace | undefined;
let initialSpace: TrackingSpace | undefined;
let client: NetworkClient | undefined;

function observeXR(event: XRDiagnosticEvent): void {
    try {
        callbacks.onDiagnostic?.(event);
    } catch {
        // Diagnostic observers must not change XR session behavior.
    }
}

function clearXR(): void {
    ++generation;
    active = false;
    running = false;
    starting = false;
    session = undefined;
    localSpace = undefined;
    initialSpace = undefined;
    device = undefined;
    client = undefined;
    drawXR = undefined;
    prepareXR = undefined;
    startXR = undefined;
    xrFormat = undefined;
    callbacks = {};
}

function failXR(error: unknown): void {
    const onFailure = callbacks.onFailure;
    void endXR().catch(() => {});
    onFailure?.(error);
}

export function webxrLinkClient(networkClient: NetworkClient | undefined): void {
    client = networkClient;
}

export async function webxrLinkDevice(dev: GPUDevice) {
    if (!active || !session) throw new Error('WebXR session is not active');
    if (device) throw new Error('WebXR device is already linked');
    device = dev;
    doDeviceInit();
}

// Called directly from Connect to preserve transient user activation.
export async function webxrStartup(observer: XRSessionCallbacks = {}): Promise<void> {
    if (starting || session || ending) throw new Error('WebXR session already started or ending');
    const xr = (navigator as XRNavigator).xr;
    if (!xr) throw new Error('WebXR is required for AR rendering');
    const current = ++generation;
    starting = true;
    callbacks = observer;
    try {
        const opened = await xr.requestSession('immersive-ar', { requiredFeatures: ['webgpu'] });
        if (current !== generation) {
            await opened.end();
            throw new Error('WebXR startup cancelled');
        }
        session = opened;
        opened.addEventListener('end', () => {
            if (current !== generation) return;
            const onEnded = callbacks.onEnded;
            clearXR();
            onEnded?.();
        });
        opened.addEventListener('visibilitychange', () => {
            if (current === generation) callbacks.onVisibility?.(opened.visibilityState, performance.now());
        });
        observeXR({ type: 'session-acquired', time: performance.now() });
        const space = await opened.requestReferenceSpace('local');
        if (current !== generation) throw new Error('WebXR startup cancelled');
        localSpace = space;
        active = true;
        starting = false;
        observeXR({ type: 'reference-space-acquired', time: performance.now() });
        callbacks.onVisibility?.(opened.visibilityState, performance.now());
    } catch (error) {
        if (current === generation) await endXR().catch(() => {});
        throw error;
    }
}

function doDeviceInit(): void {
    const xrSession = session!;
    const gpu = device!;
    const current = generation;
    const binding = new XRGPUBinding(xrSession, gpu);

    const colorFormat = binding.getPreferredColorFormat();
    xrFormat = colorFormat;
    const depthStencilFormat = 'depth24plus';
    let lastLog = 0;

    const layer = binding.createProjectionLayer({
        colorFormat,
        depthStencilFormat,
    });

    xrSession.updateRenderState({
        layers: [layer],
    });
    observeXR({ type: 'layer-configured', time: performance.now() });

    const onXRFrame = (time: number, frame: TrackingFrame): void => {
        if (!active || !running || current !== generation) return;
        observeXR({ type: 'callback-entered', time: performance.now() });
        const stats = { tracked: false, viewCount: 0, drawnViews: 0, submitted: false,
            viewports: [] as { width: number; height: number }[], drawState: undefined as NetworkDrawState | undefined };
        try {
            xrSession.requestAnimationFrame(onXRFrame);
            if (!initialSpace) {
                const initialPose = frame.getViewerPose(localSpace!);
                if (!initialPose) {
                    observeXR({ type: 'untracked-pose', time: performance.now() });
                    callbacks.onFrame?.(performance.now(), stats);
                    return;
                }
                initialSpace = localSpace?.getOffsetReferenceSpace(initialPose.transform);
                console.info('AR tracking origin established');
            }

            const pose = frame.getViewerPose(initialSpace!);
            if (!pose) {
                observeXR({ type: 'untracked-pose', time: performance.now() });
                callbacks.onFrame?.(performance.now(), stats);
                return;
            }
            const viewports: { width: number; height: number }[] = [];
            stats.tracked = true;
            stats.viewCount = pose.views.length;
            stats.viewports = viewports;
            observeXR({ type: 'tracked-pose', time: performance.now() });
            // One synchronous snapshot describes the completed bound used by every view.
            stats.drawState = prepareXR?.(performance.now()) || undefined;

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

            const encoder = gpu.createCommandEncoder();
            for (const [index, view] of pose.views.entries()) {
                const subImage = binding.getViewSubImage(layer, view);

                const pass = encoder.beginRenderPass({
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
                viewports.push({ width: viewport.width, height: viewport.height });
                pass.setViewport(
                    viewport.x, viewport.y,
                    viewport.width, viewport.height,
                    0, 1
                );

                if (drawXR?.(pass, view, index)) ++stats.drawnViews;

                pass.end();
            }

            gpu.queue.submit([encoder.finish()]);
            stats.submitted = true;
            const submittedAt = performance.now();
            observeXR({ type: 'frame-submitted', time: submittedAt,
                viewCount: stats.viewCount, drawnViews: stats.drawnViews, drawState: stats.drawState });
            const onFrameEvent = callbacks.onFrameEvent;
            if (onFrameEvent) {
                onFrameEvent('submit', submittedAt);
                void gpu.queue.onSubmittedWorkDone().then(() => {
                    if (current === generation && active) onFrameEvent('complete', performance.now());
                }, error => {
                    if (current === generation) failXR(error);
                });
            }
            callbacks.onFrame?.(submittedAt, stats);
        } catch (error) {
            failXR(error);
        }
    };

    startXR = () => { xrSession.requestAnimationFrame(onXRFrame); };
}
