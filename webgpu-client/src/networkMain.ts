import { webxrLinkClient, webxrLinkDevice, webxrStartup, linkXRRenderer, startXRRendering, getXRColorFormat, endXR } from './webxr/startup';
import { NetworkClient } from './network/networkClient';
import { NETWORK_PACKET_HEADER_BYTES } from './network/packetWire';
import { addReportButton, captureClientReference, NetworkBenchmark } from './diagnostics/networkDiagnostics';
import type { ClientReference, XRFrameStats, XRVisibility } from './diagnostics/networkDiagnostics';
import { SessionDiagnostics } from './diagnostics/sessionDiagnostics';
import { defaultNetworkUrl } from './network/networkUrl';
import { PACKED_UPDATE_BOID_BYTES, PACKED_NEW_BOID_BYTES } from './network/cudaPacket';
import { configureCanvas, initWebGPU } from './renderer';
import { NetworkRenderer } from './renderers/networkRenderer';
import { createFishPackGeometry, FISH_PACK_INFO } from './assets/fishGeometry';
import { NETWORK_GEOMETRY_SCALE, NETWORK_HEADING_DEADBAND_STEPS, NETWORK_SCENE_UP } from './config';
import { checkedGpuWork } from './renderers/networkDecoder';
import { NetworkStage } from './stage/networkStage';
import { networkSwimmingReport, selectNetworkSwimming } from './stage/networkSwimming';
import { packetDecodeComputeSrc } from './shaders/shaders';
import type { CameraPose } from './network/sessionWire';

const urlInput = document.getElementById('hostUrl') as HTMLInputElement;
urlInput.value = defaultNetworkUrl(new URL(window.location.href));
const connectButton = document.getElementById('connectButton') as HTMLButtonElement;
const disconnectButton = document.getElementById('disconnectButton') as HTMLButtonElement;
const status = document.getElementById('status')!;
const cameraInfo = document.getElementById('cameraInfo')!;
const cameraProjection = document.getElementById('cameraProjection')!;
const packetCount = document.getElementById('packetCount')!;
const updateRate = document.getElementById('updateRate')!;
const lastSequence = document.getElementById('lastSequence')!;
const recordCounts = document.getElementById('recordCounts')!;
const canvas = document.getElementById('networkCanvas') as HTMLCanvasElement;
const renderRate = document.getElementById('renderRate')!;

let client: NetworkClient | undefined;
let device: GPUDevice | undefined;
let canvasContext: GPUCanvasContext | undefined;
let renderer: NetworkRenderer | undefined;
let stopSession: ((reason: string) => void) | undefined;

function releaseGPU(): void {
    renderer?.dispose();
    renderer = undefined;
    canvasContext?.unconfigure();
    canvasContext = undefined;
    device?.destroy();
    device = undefined;
}

async function connect(): Promise<void> {
    connectButton.disabled = true;
    urlInput.disabled = true;
    status.textContent = 'Initializing WebGPU';
    if (!window.isSecureContext) throw new Error('Use trusted HTTPS for network decoding');
    if (!urlInput.value) throw new Error('No WebSocket endpoint configured');
    const endpoint = new URL(urlInput.value);
    if (endpoint.protocol !== 'ws:' && endpoint.protocol !== 'wss:') {
        throw new Error('Expected a ws:// or wss:// endpoint');
    }
    if (window.location.protocol === 'https:' && endpoint.protocol !== 'wss:') {
        throw new Error('HTTPS pages require a wss:// endpoint');
    }
    const params = new URL(window.location.href).searchParams;
    const interpolateParams = params.getAll('interpolate');
    if (interpolateParams.length > 1 || interpolateParams.some(value => value !== '0' && value !== '1')) {
        throw new Error('interpolate must be 0 or 1 and specified only once');
    }
    const interpolate = interpolateParams[0] !== '0';
    const swim = selectNetworkSwimming(params);
    const swimming = networkSwimmingReport(swim);
    const orientation = {
        version: 1, representation: 'quaternion-xyzw', heading: 'decoded-displacement',
        transport: 'shortest-swing', roll: 'transport',
        interpolation: interpolate ? 'shortest-arc-nlerp' : 'none', firstUpdate: 'hold',
        deadbandSteps: NETWORK_HEADING_DEADBAND_STEPS, railPolicy: 'hold',
        sceneUp: [...NETWORK_SCENE_UP], unknown: 'scene-default',
        geometry: FISH_PACK_INFO.id, geometryScale: NETWORK_GEOMETRY_SCALE,
        speciesCount: FISH_PACK_INFO.speciesCount,
    };
    const mesh = { ...FISH_PACK_INFO, geometryScale: NETWORK_GEOMETRY_SCALE,
        scaledLength: FISH_PACK_INFO.normalizedLength * NETWORK_GEOMETRY_SCALE };
    const captureParam = params.get('capture');
    const captureSequence = captureParam === null ? undefined : Number(captureParam);
    if (captureParam !== null && (!/^\d+$/.test(captureParam) || !Number.isSafeInteger(captureSequence) ||
        captureSequence! > 0xfffffffe)) throw new Error('Invalid reference capture sequence');
    const benchmark = params.get('benchmark') === '1' ? new NetworkBenchmark() : undefined;
    if (benchmark && captureSequence !== undefined) throw new Error('Run capture and benchmark separately');
    const diagnostics = new SessionDiagnostics(performance.now());
    let cameraIndex = -1;
    let assignedCapacity = 0;
    let expectedClients = 0;
    let colorTargetFormat: GPUTextureFormat | undefined;
    let stage: NetworkStage | undefined;
    let presentationReport: ReturnType<NetworkStage['presentationReport']> | undefined;
    let reference: ClientReference | undefined;
    let stopped = false;
    let stopReason: string | undefined;
    let cleanupError: string | undefined;
    let xrVisibility: XRVisibility | undefined;
    let xrSubmissions = 0;
    let xrBoidFrames = 0;
    let xrMeasurementStart: number | undefined;
    const referenceButton = captureSequence === undefined ? undefined : addReportButton(
        `Waiting for reference sequence ${captureSequence}`, `client-reference-${captureSequence}.json`, () => reference);
    if (referenceButton) referenceButton.disabled = true;
    addReportButton('Download session diagnostics (S1)', 'session-diagnostics.json', () => ({
        version: 1, renderer: 'webxr', benchmarkVariant: 'fish-pack-webxr-v1', orientation,
        mesh: { ...mesh, colorTargetFormat: colorTargetFormat ?? null },
        swimming,
        interpolation: { enabled: interpolate, method: 'linear-position', timing: 'decode-completion-interval' },
        endpoint: endpoint.href, cameraIndex, slotCapacity: assignedCapacity, expectedClients,
        userAgent: navigator.userAgent, status: status.textContent,
        sessionStopReason: stopReason ?? null, cleanupError: cleanupError ?? null,
        sessionDiagnostics: diagnostics.report(performance.now()),
        presentation: presentationReport ?? stage?.presentationReport() ?? null,
    }));
    const benchmarkButton = benchmark ? addReportButton('Download fish pack AR benchmark (5s warmup, 30s sample)',
        'network-benchmark.json', () => ({ version: 1, cameraIndex, slotCapacity: assignedCapacity, expectedClients, endpoint: endpoint.href,
            renderer: 'webxr', benchmarkVariant: 'fish-pack-webxr-v1', orientation,
            mesh: { ...mesh, colorTargetFormat: colorTargetFormat ?? null },
            swimming,
            interpolation: { enabled: interpolate, method: 'linear-position', timing: 'decode-completion-interval' },
            frameSource: 'XRSession.requestAnimationFrame', completionSource: 'GPUQueue.onSubmittedWorkDone',
            packetTiming: 'decode-completion', byteScope: 'N1 simulation messages only',
            canvasIsXRTarget: false, sessionStopReason: stopReason ?? null, cleanupError: cleanupError ?? null,
            sessionDiagnostics: diagnostics.report(performance.now()),
            presentation: presentationReport ?? stage?.presentationReport() ?? null,
            canvasAtExport: [canvas.width, canvas.height], devicePixelRatioAtExport: window.devicePixelRatio,
            userAgent: navigator.userAgent, status: status.textContent, ...benchmark.report(performance.now()) })) : undefined;
    if (benchmarkButton) benchmarkButton.disabled = true;
    const visibility = () => benchmark?.visibility(document.hidden, performance.now());

    const finish = (reason: string): void => {
        if (stopped) return;
        stopped = true;
        stopReason = reason;
        presentationReport = stage?.presentationReport();
        stage?.dispose();
        renderer?.dispose();
        diagnostics.stop(reason, performance.now());
        benchmark?.stop(performance.now());
        document.removeEventListener('visibilitychange', visibility);
        status.textContent = `${reason}. Restart the host and reload this page for a fresh session.`;
        updateRate.textContent = '—';
        renderRate.textContent = '—';
        disconnectButton.disabled = true;
        webxrLinkClient(undefined);
        client?.close(reason);
        void endXR().catch(error => {
            cleanupError = error instanceof Error ? error.message : String(error);
            diagnostics.cleanupFailed(cleanupError, performance.now());
        }).finally(() => {
            stage?.dispose();
            stage = undefined;
            releaseGPU();
        });
    };
    stopSession = finish;
    disconnectButton.disabled = false;
    diagnostics.mark('xr-session-requested', performance.now());
    const xrReady = webxrStartup({
        onDiagnostic: event => diagnostics.xrEvent(event),
        onFrame: (time: number, frame: XRFrameStats) => {
            if (stopped) return;
            benchmark?.xrFrame(time, frame);
            refreshPacketRate(time);
            xrSubmissions += Number(frame.submitted);
            xrBoidFrames += Number(frame.submitted && frame.drawnViews > 0);
            xrMeasurementStart ??= time;
            const elapsed = time - xrMeasurementStart;
            if (elapsed >= 500) {
                const visibilityLabel = xrVisibility === 'visible-blurred' ? ' · XR blurred' : '';
                renderRate.textContent = `${(xrSubmissions * 1000 / elapsed).toFixed(1)} XR submissions/s · ${(xrBoidFrames * 1000 / elapsed).toFixed(1)} boid frames/s${visibilityLabel}`;
                xrSubmissions = 0;
                xrBoidFrames = 0;
                xrMeasurementStart = time;
            }
        },
        onFrameEvent: benchmark ? (event, time) => benchmark.frame(event, time) : undefined,
        onVisibility: (state, time) => {
            if (stopped) return;
            xrVisibility = state;
            diagnostics.xrVisibility(state);
            benchmark?.xrVisibility(state, time);
            xrSubmissions = 0;
            xrBoidFrames = 0;
            xrMeasurementStart = undefined;
            if (state === 'hidden') {
                renderRate.textContent = 'XR hidden';
                updateRate.textContent = '—';
            }
            else if (state === 'visible-blurred') renderRate.textContent = 'XR blurred';
            else renderRate.textContent = 'Waiting for XR frames';
        },
        onEnded: () => finish('WebXR session ended'),
        onFailure: error => {
            const reason = `WebXR: ${error instanceof Error ? error.message : String(error)}`;
            diagnostics.failure('webxr', reason, performance.now());
            finish(reason);
        },
    });
    diagnostics.mark('gpu-device-requested', performance.now());
    const gpuReady = initWebGPU().then(gpu => {
        if (stopped) {
            gpu.destroy();
            throw new Error('Session startup cancelled');
        }
        device = gpu;
        diagnostics.mark('gpu-device-acquired', performance.now());
        return gpu;
    });
    const [gpu] = await Promise.all([gpuReady, xrReady]);
    if (stopped) return;
    await webxrLinkDevice(gpu);
    if (stopped) return;
    let decoded = 0;
    let intervalCount = 0;
    let measurementStart = performance.now();
    let gpuFailure: string | undefined;

    function refreshPacketRate(now: number): void {
        const elapsed = now - measurementStart;
        if (elapsed < 500) return;
        updateRate.textContent = `${(intervalCount * 1000 / elapsed).toFixed(1)} decoded packets/s`;
        intervalCount = 0;
        measurementStart = now;
    }

    gpu.addEventListener('uncapturederror', event => {
        if (stopped) return;
        gpuFailure = `WebGPU: ${event.error.message}`;
        diagnostics.failure('webgpu-uncaptured-error', gpuFailure, performance.now());
        finish(gpuFailure);
    });
    void gpu.lost.then(info => {
        if (stopped) return;
        gpuFailure = `WebGPU device lost: ${info.message || info.reason}`;
        diagnostics.failure('webgpu-device-lost', gpuFailure, performance.now());
        finish(gpuFailure);
    });

    const { context } = await checkedGpuWork(gpu, async () => {
        const configured = configureCanvas(gpu, canvas);
        canvasContext = configured.context;
        return configured;
    });
    if (stopped) return;
    if (gpuFailure) throw new Error(gpuFailure);
    diagnostics.mark('canvas-configured', performance.now());

    status.textContent = 'Connecting to host';
    client = new NetworkClient(endpoint.href, {
        onAssignment: async assignment => {
            cameraIndex = assignment.cameraIndex;
            assignedCapacity = assignment.slotCapacity;
            expectedClients = assignment.expectedClients;
            cameraInfo.textContent = `Camera ${assignment.cameraIndex} · ${assignment.slotCapacity.toLocaleString()} slots · ${assignment.expectedClients} participants`;
            status.textContent = 'Initializing decoder and renderer';
            diagnostics.mark('decoder-initialization-started', performance.now());
            stage = await NetworkStage.create(gpu, assignment.slotCapacity, packetDecodeComputeSrc, interpolate, swim);
            if (stopped || client?.closed) {
                stage.dispose();
                return;
            }
            diagnostics.mark('decoder-initialized', performance.now());
            const networkStage = stage;
            diagnostics.mark('render-pipeline-construction-started', performance.now());
            await checkedGpuWork(gpu, async () => {
                colorTargetFormat = getXRColorFormat();
                renderer = new NetworkRenderer(gpu, context, canvas, colorTargetFormat, networkStage, renderRate,
                    error => finish(error instanceof Error ? error.message : String(error)), undefined, createFishPackGeometry());
            });
            if (stopped) return;
            if (gpuFailure) throw new Error(gpuFailure);
            diagnostics.mark('render-pipeline-construction-completed', performance.now());
            linkXRRenderer(
                (...args) => renderer?.drawXR(...args) ?? false,
                time => renderer?.prepareFrame(time),
            );
            if (!client?.closed) status.textContent = 'Ready · waiting for START';
        },
        onStarted: () => {
            if (!renderer) throw new Error('Network renderer not initialized');
            status.textContent = 'Streaming';
            measurementStart = performance.now();
            xrMeasurementStart = measurementStart;
            if (benchmark) {
                benchmark.start(measurementStart, document.hidden);
                document.addEventListener('visibilitychange', visibility);
                benchmarkButton!.disabled = false;
            }
            startXRRendering();
        },
        onPacket: async packet => {
            if (stopped) return;
            if (!stage) throw new Error('Network stage not initialized');
            const networkStage = stage;
            const cameraData = packet.newBoids.header.camera;
            if (gpuFailure) throw new Error(gpuFailure);
            const decodeStart = performance.now();
            diagnostics.decodeStarted(packet.update.header.sequence, decodeStart);
            try {
                await networkStage.decode(packet);
            } catch (error) {
                if (stopped) return;
                diagnostics.failure('stage-decode', error instanceof Error ? error.message : String(error), performance.now());
                throw error;
            }
            if (stopped || client?.closed) return;
            diagnostics.decodeCompleted(packet.update.header.sequence, performance.now());
            if (gpuFailure) throw new Error(gpuFailure);
            if (client?.closed) return;
            if (benchmark) benchmark.packet(performance.now(), decodeStart, NETWORK_PACKET_HEADER_BYTES +
                packet.update.bytes.byteLength + packet.newBoids.bytes.byteLength);
            if (captureSequence === packet.update.header.sequence && !client?.closed) {
                reference = await captureClientReference(gpu, networkStage, cameraIndex, packet);
                if (!client?.closed && !gpuFailure) {
                    referenceButton!.textContent = `Download camera ${cameraIndex} sequence ${captureSequence} reference`;
                    referenceButton!.disabled = false;
                }
            }
            if (gpuFailure) throw new Error(gpuFailure);
            if (client?.closed) return;
            cameraProjection.textContent = `(${cameraData.position.map(value => value.toFixed(2)).join(', ')}) · aspect ${networkStage.camera.aspectRatio.toFixed(3)}`;
            ++decoded;
            ++intervalCount;
            packetCount.textContent = decoded.toLocaleString();
            lastSequence.textContent = String(packet.update.header.sequence);
            recordCounts.textContent = `${packet.update.bytes.byteLength / PACKED_UPDATE_BOID_BYTES} update · ${packet.newBoids.bytes.byteLength / PACKED_NEW_BOID_BYTES} new`;
            refreshPacketRate(performance.now());
        },
        onClosed: finish,
        onDiagnostic: event => diagnostics.network(event),
    });
    diagnostics.mark('socket-created', performance.now());
    webxrLinkClient(client);
    disconnectButton.disabled = false;
    if (gpuFailure) client.close(gpuFailure);

}

export function sendCameraPacket(pose: CameraPose): void {
    client?.sendCameraPose(pose);
}

connectButton.addEventListener('click', () => {
    if (connectButton.disabled) return;
    void connect().catch(error => {
        const reason = error instanceof Error ? error.message : String(error);
        if (stopSession) stopSession(reason);
        else status.textContent = `${reason}. Reload to retry.`;
    });
});
disconnectButton.addEventListener('click', () => stopSession?.('Client disconnected'));
window.addEventListener('pagehide', () => stopSession?.('Page closed'));
