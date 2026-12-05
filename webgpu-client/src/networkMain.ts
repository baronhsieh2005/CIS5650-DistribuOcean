import { webxrLinkClient, webxrLinkDevice, webxrStartup, linkXRRenderer, startXRRendering, getXRColorFormat, endXR } from './webxr/startup';
import { NetworkClient } from './network/networkClient';
import { NETWORK_PACKET_HEADER_BYTES } from './network/packetWire';
import { addReportButton, captureClientReference, NetworkBenchmark } from './diagnostics/networkDiagnostics';
import type { ClientReference } from './diagnostics/networkDiagnostics';
import { defaultNetworkUrl } from './network/networkUrl';
import { PACKED_UPDATE_BOID_BYTES, PACKED_NEW_BOID_BYTES } from './network/cudaPacket';
import { configureCanvas, initWebGPU } from './renderer';
import { NetworkRenderer } from './renderers/networkRenderer';
import { checkedGpuWork } from './renderers/networkDecoder';
import { NetworkStage } from './stage/networkStage';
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

function releaseGPU(): void {
    renderer?.dispose();
    renderer = undefined;
    canvasContext?.unconfigure();
    canvasContext = undefined;
    device?.destroy();
    device = undefined;
}

async function connect(xrReady: Promise<void>): Promise<void> {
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
    const captureParam = params.get('capture');
    const captureSequence = captureParam === null ? undefined : Number(captureParam);
    if (captureParam !== null && (!/^\d+$/.test(captureParam) || !Number.isSafeInteger(captureSequence) ||
        captureSequence! > 0xfffffffe)) throw new Error('Invalid reference capture sequence');
    const benchmark = params.get('benchmark') === '1' ? new NetworkBenchmark() : undefined;
    if (benchmark && captureSequence !== undefined) throw new Error('Run capture and benchmark separately');
    let cameraIndex = -1;
    let assignedCapacity = 0;
    let expectedClients = 0;
    let reference: ClientReference | undefined;
    const referenceButton = captureSequence === undefined ? undefined : addReportButton(
        `Waiting for reference sequence ${captureSequence}`, `client-reference-${captureSequence}.json`, () => reference);
    if (referenceButton) referenceButton.disabled = true;
    const benchmarkButton = benchmark ? addReportButton('Download R3 benchmark (5s warmup, 30s sample)',
        'network-benchmark.json', () => ({ version: 1, cameraIndex, slotCapacity: assignedCapacity, expectedClients, endpoint: endpoint.href,
            canvasAtExport: [canvas.width, canvas.height], devicePixelRatioAtExport: window.devicePixelRatio,
            userAgent: navigator.userAgent, status: status.textContent, ...benchmark.report(performance.now()) })) : undefined;
    if (benchmarkButton) benchmarkButton.disabled = true;
    const visibility = () => benchmark?.visibility(document.hidden, performance.now());

    device = await initWebGPU();
    const gpu = device;
    await xrReady;
    await webxrLinkDevice(gpu);
    let stage: NetworkStage | undefined;
    let decoded = 0;
    let intervalCount = 0;
    let measurementStart = performance.now();
    let gpuFailure: string | undefined;

    gpu.addEventListener('uncapturederror', event => {
        gpuFailure = `WebGPU: ${event.error.message}`;
        client?.close(gpuFailure);
    });
    void gpu.lost.then(info => {
        gpuFailure = `WebGPU device lost: ${info.message || info.reason}`;
        client?.close(gpuFailure);
    });

    const { context, format } = await checkedGpuWork(gpu, async () => {
        const configured = configureCanvas(gpu, canvas);
        canvasContext = configured.context;
        return configured;
    });
    if (gpuFailure) throw new Error(gpuFailure);

    status.textContent = 'Connecting to host';
    client = new NetworkClient(endpoint.href, {
        onAssignment: async assignment => {
            cameraIndex = assignment.cameraIndex;
            assignedCapacity = assignment.slotCapacity;
            expectedClients = assignment.expectedClients;
            cameraInfo.textContent = `Camera ${assignment.cameraIndex} · ${assignment.slotCapacity.toLocaleString()} slots · ${assignment.expectedClients} participants`;
            status.textContent = 'Initializing decoder and renderer';
            stage = await NetworkStage.create(gpu, assignment.slotCapacity, packetDecodeComputeSrc);
            if (client?.closed) return;
            const networkStage = stage;
            await checkedGpuWork(gpu, async () => {
                renderer = new NetworkRenderer(gpu, context, canvas, getXRColorFormat(), networkStage, renderRate,
                    error => client?.close(error instanceof Error ? error.message : String(error)),
                    benchmark ? (event, time) => benchmark.frame(event, time) : undefined);
            });
            if (gpuFailure) throw new Error(gpuFailure);
            linkXRRenderer((pass, view, index) => renderer?.drawXR(pass, view, index));
            if (!client?.closed) status.textContent = 'Ready · waiting for START';
        },
        onStarted: () => {
            if (!renderer) throw new Error('Network renderer not initialized');
            startXRRendering();
            status.textContent = 'Streaming';
            measurementStart = performance.now();
            if (benchmark) {
                benchmark.start(measurementStart, document.hidden);
                document.addEventListener('visibilitychange', visibility);
                benchmarkButton!.disabled = false;
            }
        },
        onPacket: async packet => {
            if (!stage) throw new Error('Network stage not initialized');
            const renderCamera = stage.camera;
            const cameraData = packet.newBoids.header.camera;
            if (gpuFailure) throw new Error(gpuFailure);
            const decodeStart = benchmark ? performance.now() : 0;
            await stage.decode(packet);
            if (gpuFailure) throw new Error(gpuFailure);
            if (client?.closed) return;
            if (benchmark) benchmark.packet(performance.now(), decodeStart, NETWORK_PACKET_HEADER_BYTES +
                packet.update.bytes.byteLength + packet.newBoids.bytes.byteLength);
            if (captureSequence === packet.update.header.sequence && !client?.closed) {
                renderer?.stop();
                reference = await captureClientReference(gpu, stage, cameraIndex, packet);
                if (!client?.closed && !gpuFailure) {
                    referenceButton!.textContent = `Download camera ${cameraIndex} sequence ${captureSequence} reference`;
                    referenceButton!.disabled = false;
                    renderer?.start();
                }
            }
            if (gpuFailure) throw new Error(gpuFailure);
            if (client?.closed) return;
            cameraProjection.textContent = `(${cameraData.position.map(value => value.toFixed(2)).join(', ')}) · aspect ${renderCamera.aspectRatio.toFixed(3)}`;
            ++decoded;
            ++intervalCount;
            packetCount.textContent = decoded.toLocaleString();
            lastSequence.textContent = String(packet.update.header.sequence);
            recordCounts.textContent = `${packet.update.bytes.byteLength / PACKED_UPDATE_BOID_BYTES} update · ${packet.newBoids.bytes.byteLength / PACKED_NEW_BOID_BYTES} new`;
            const now = performance.now();
            const elapsed = now - measurementStart;
            if (elapsed >= 500) {
                updateRate.textContent = `${(intervalCount * 1000 / elapsed).toFixed(1)} Hz`;
                intervalCount = 0;
                measurementStart = now;
            }
        },
        onClosed: reason => {
            webxrLinkClient(undefined);
            benchmark?.stop(performance.now());
            document.removeEventListener('visibilitychange', visibility);
            status.textContent = `${reason}. Restart the host and reload this page for a fresh session.`;
            updateRate.textContent = '—';
            renderRate.textContent = '—';
            disconnectButton.disabled = true;
            void endXR();
            releaseGPU();
        },
    });
    webxrLinkClient(client);
    disconnectButton.disabled = false;
    if (gpuFailure) client.close(gpuFailure);

}

export function sendCameraPacket(pose: CameraPose): void {
    client?.sendCameraPose(pose);
}

connectButton.addEventListener('click', () => {
    const xrReady = webxrStartup();
    void connect(xrReady).catch(error => {
        void endXR();
        status.textContent = `${error instanceof Error ? error.message : String(error)}. Reload to retry.`;
        releaseGPU();
    });
});
disconnectButton.addEventListener('click', () => client?.close());
window.addEventListener('pagehide', () => client?.close());
