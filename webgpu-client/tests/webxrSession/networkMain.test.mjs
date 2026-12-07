import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { afterEach, test } from 'node:test';

const require = createRequire(import.meta.url);
const compiled = name => resolve('.xr-test/client', name);
const originalGlobals = new Map(['window', 'document', 'navigator', 'performance'].map(name =>
    [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
const cachedModules = new Map();

function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

function setGlobal(name, value) {
    Object.defineProperty(globalThis, name, { configurable: true, value });
}

function replaceModule(name, exports) {
    const filename = compiled(name);
    if (!cachedModules.has(filename)) cachedModules.set(filename, require.cache[filename]);
    require.cache[filename] = { id: filename, filename, loaded: true, exports };
}

function freshModule(name) {
    const filename = compiled(name);
    if (!cachedModules.has(filename)) cachedModules.set(filename, require.cache[filename]);
    delete require.cache[filename];
    return require(filename);
}

function target() {
    const listeners = new Map();
    return {
        listeners, textContent: '', disabled: false, value: '', width: 320, height: 240,
        addEventListener(type, callback) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(callback);
        },
        removeEventListener(type, callback) { listeners.get(type)?.delete(callback); },
        emit(type, event = {}) { for (const callback of [...(listeners.get(type) ?? [])]) callback(event); },
    };
}

async function settle() {
    await new Promise(resolve => setImmediate(resolve));
}

function makeRig(options = {}) {
    const events = [], clients = [], renderers = [], reports = [];
    const elements = new Map();
    const element = id => {
        if (!elements.has(id)) elements.set(id, target());
        return elements.get(id);
    };
    let now = 0;
    let xrCallbacks;
    let xrDraw;
    let xrPrepare;
    let xrClient;
    const document = { ...target(), hidden: false, getElementById: element };
    const window = { ...target(), location: new URL(options.url ?? 'https://demo.test/network/index.html'),
        isSecureContext: options.secure ?? true, devicePixelRatio: 2 };
    setGlobal('window', window);
    setGlobal('document', document);
    setGlobal('navigator', { userAgent: 'controlled Node test' });
    setGlobal('performance', { now: () => now });
    const lost = deferred();
    const gpu = { ...target(), lost: lost.promise,
        destroy() { events.push(['gpuDestroy']); } };
    const context = { unconfigure() { events.push(['canvasUnconfigure']); } };
    let stageDisposed = false;
    const stage = { camera: { aspectRatio: 16 / 9 }, renderable: true, boids: { nextState: {} }, slotCapacity: 4,
        interpolation: { enabled: true, destroy() { events.push(['interpolationDestroy']); } },
        presentationReport() { return { version: 1, variant: 'o2-banked-presentation-v1', status: stageDisposed ? 'disposed' : 'ready' }; },
        dispose() {
            if (stageDisposed) return;
            stageDisposed = true;
            this.renderable = false;
            events.push(['stageDispose']);
            this.interpolation.destroy();
        },
        async decode(packet) { events.push(['decode', packet.update.header.sequence]); await options.decode?.promise; } };

    replaceModule('webxr/startup.js', {
        webxrStartup(callbacks) {
            events.push(['xrRequest']); xrCallbacks = callbacks;
            return options.xr?.promise ?? Promise.resolve();
        },
        async webxrLinkDevice(value) { events.push(['xrDevice', value]); },
        webxrLinkClient(value) { xrClient = value; events.push(['xrClient', value]); },
        linkXRRenderer(draw, prepare) { xrDraw = draw; xrPrepare = prepare; },
        startXRRendering() { events.push(['xrStart']); },
        getXRColorFormat() { return 'rgba8unorm'; },
        endXR() { events.push(['xrEnd']); return options.end?.promise ?? Promise.resolve(); },
    });
    replaceModule('renderer.js', {
        initWebGPU() { events.push(['gpuRequest']); return options.gpu?.promise ?? Promise.resolve(gpu); },
        configureCanvas(value) { assert.equal(value, gpu); events.push(['canvasConfigure']); return { context, format: 'bgra8unorm' }; },
    });
    replaceModule('renderers/networkDecoder.js', { checkedGpuWork: async (_gpu, work) => work() });
    replaceModule('stage/networkStage.js', { NetworkStage: { async create(_gpu, capacity, source, enabled = true) {
        events.push(['stageCreate', capacity, source, enabled]);
        stage.interpolation.enabled = enabled;
        await options.stage?.promise;
        return stage;
    } } });
    replaceModule('shaders/shaders.js', { packetDecodeComputeSrc: 'controlled shader' });
    replaceModule('renderers/networkRenderer.js', { NetworkRenderer: class {
        disposed = false;
        constructor(_gpu, _context, _canvas, format) { this.format = format; renderers.push(this); }
        drawXR() { events.push(['drawXR']); return stage.renderable; }
        prepareFrame(time) { events.push(['prepareFrame', time]); }
        start() { events.push(['canvasStart']); }
        stop() { events.push(['canvasStop']); }
        dispose() { if (this.disposed) return; this.disposed = true; events.push(['rendererDispose']); stage.dispose(); }
    } });
    replaceModule('network/networkClient.js', { NetworkClient: class {
        closed = false;
        constructor(url, callbacks) { this.url = url; this.callbacks = callbacks; clients.push(this); events.push(['socket', url]); }
        close(reason = 'Client disconnected') {
            if (this.closed) return;
            this.closed = true;
            events.push(['clientClose', reason]);
            this.callbacks.onClosed(reason);
        }
        sendCameraPose(pose) { events.push(['pose', pose]); }
    } });
    const diagnostics = freshModule('diagnostics/networkDiagnostics.js');
    replaceModule('diagnostics/networkDiagnostics.js', { ...diagnostics,
        addReportButton(label, filename, report) {
            const button = target(); button.textContent = label;
            reports.push({ filename, report, button });
            return button;
        },
        async captureClientReference(_gpu, _stage, cameraIndex, packet) {
            events.push(['capture', cameraIndex, packet.update.header.sequence]);
            return { version: 1, cameraIndex, sequence: packet.update.header.sequence };
        },
    });
    const main = freshModule('networkMain.js');
    return {
        main, events, clients, renderers, reports, element, document, window, gpu, lost, stage,
        get xrCallbacks() { return xrCallbacks; },
        get xrClient() { return xrClient; },
        get xrDraw() { return xrDraw; },
        get xrPrepare() { return xrPrepare; },
        count: name => events.filter(event => event[0] === name).length,
        setTime(time) { now = time; },
        click() { element('connectButton').emit('click'); },
        report() { return reports.find(item => item.filename === 'network-benchmark.json').report(); },
        async stream() {
            this.click(); await settle();
            assert.equal(clients.length, 1);
            await clients[0].callbacks.onAssignment({ cameraIndex: 0, slotCapacity: 4, expectedClients: 1 });
            clients[0].callbacks.onStarted();
        },
    };
}

function packet(sequence = 0) {
    return { update: { header: { sequence }, bytes: new Uint8Array(6) },
        newBoids: { header: { camera: { position: [0, 0, 0] } }, bytes: new Uint8Array(6) } };
}

const stereoFrame = { tracked: true, viewCount: 2, drawnViews: 2, submitted: true,
    viewports: [{ width: 640, height: 480 }, { width: 640, height: 480 }] };

function orientationMetadata(enabled) {
    return { version: 1, representation: 'quaternion-xyzw', heading: 'decoded-displacement',
        transport: 'shortest-swing', roll: 'transport', interpolation: enabled ? 'shortest-arc-nlerp' : 'none',
        firstUpdate: 'hold', deadbandSteps: 4, railPolicy: 'hold', sceneUp: [0, 0, 1], unknown: 'scene-default',
        geometry: 'indexed-tetrahedron', geometryScale: 0.25, vertexCount: 12, indexCount: 12 };
}

afterEach(() => {
    for (const [filename, original] of cachedModules) {
        if (original) require.cache[filename] = original;
        else delete require.cache[filename];
    }
    cachedModules.clear();
    for (const [name, descriptor] of originalGlobals) {
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else delete globalThis[name];
    }
});

test('invalid endpoint and diagnostic combinations have no XR, GPU or socket side effects', async () => {
    const invalid = makeRig();
    invalid.element('hostUrl').value = 'https://not-a-websocket.test';
    invalid.click(); await settle();
    assert.match(invalid.element('status').textContent, /ws:\/\/ or wss:\/\//);
    assert.equal(invalid.count('xrRequest'), 0);
    assert.equal(invalid.count('gpuRequest'), 0);
    assert.equal(invalid.count('socket'), 0);
    const diagnostics = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1&capture=20' });
    diagnostics.click(); await settle();
    assert.match(diagnostics.element('status').textContent, /capture and benchmark separately/);
    assert.equal(diagnostics.count('xrRequest'), 0);
    assert.equal(diagnostics.count('gpuRequest'), 0);
});

test('click starts XR synchronously, waits for both resources and prevents duplicate connects', async () => {
    const xr = deferred(), gpu = deferred();
    const r = makeRig({ xr, gpu });
    r.click(); r.click();
    assert.equal(r.count('xrRequest'), 1);
    assert.equal(r.count('gpuRequest'), 1);
    assert.equal(r.count('socket'), 0);
    xr.resolve(); await settle();
    assert.equal(r.count('socket'), 0);
    gpu.resolve(r.gpu); await settle();
    assert.equal(r.count('socket'), 1);
    assert.equal(r.count('xrStart'), 0);
    assert.equal(r.xrClient, r.clients[0]);
    await r.clients[0].callbacks.onAssignment({ cameraIndex: 0, slotCapacity: 4, expectedClients: 1 });
    assert.equal(r.renderers[0].format, 'rgba8unorm');
    assert.equal(r.xrDraw({}, {}, 0), true);
    assert.equal(r.count('xrStart'), 0);
    r.clients[0].callbacks.onStarted();
    assert.equal(r.count('xrStart'), 1);
    assert.equal(r.count('canvasStart'), 0);
    assert.equal(r.xrCallbacks.onFrameEvent, undefined);
});

test('an early XR rejection is handled while GPU preparation is pending and late GPU state is destroyed', async () => {
    const xr = deferred(), gpu = deferred();
    const r = makeRig({ xr, gpu });
    r.click();
    xr.reject(new Error('AR permission denied'));
    await settle();
    assert.match(r.element('status').textContent, /AR permission denied/);
    assert.equal(r.count('xrEnd'), 1);
    assert.equal(r.count('socket'), 0);
    gpu.resolve(r.gpu); await settle();
    assert.equal(r.count('gpuDestroy'), 1);
    assert.equal(r.count('canvasConfigure'), 0);
    assert.equal(r.count('socket'), 0);
});

test('page exit cancels pending setup without a socket or leaked late device', async () => {
    const xr = deferred(), gpu = deferred();
    const r = makeRig({ xr, gpu });
    r.click(); r.window.emit('pagehide');
    await settle();
    xr.resolve(); gpu.resolve(r.gpu); await settle();
    assert.equal(r.count('socket'), 0);
    assert.equal(r.count('gpuDestroy'), 1);
    assert.equal(r.count('xrEnd'), 1);
    assert.match(r.element('status').textContent, /Page closed/);
});

test('benchmark observes actual XR hooks, decode completions and separate visibility sources', async () => {
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1' });
    await r.stream();
    r.xrCallbacks.onVisibility('visible', 0);
    r.setTime(6000);
    r.xrCallbacks.onFrameEvent('submit', 6000);
    r.xrCallbacks.onFrame(6000, stereoFrame);
    await r.clients[0].callbacks.onPacket(packet());
    r.xrCallbacks.onFrameEvent('complete', 6010);
    r.setTime(6500);
    const report = r.report();
    assert.equal(report.renderer, 'webxr');
    assert.equal(report.benchmarkVariant, 'b2-webxr-v1');
    assert.deepEqual(report.interpolation, { enabled: true, method: 'linear-position', timing: 'decode-completion-interval' });
    assert.deepEqual(report.orientation, orientationMetadata(true));
    assert.equal(report.canvasIsXRTarget, false);
    assert.equal(report.packetTiming, 'decode-completion');
    assert.equal(report.submittedFrames, 1);
    assert.equal(report.completedFrames, 1);
    assert.equal(report.decodedPackets, 1);
    assert.equal(report.applicationBytes, 104);
    assert.equal(report.webxr.boidFrames, 1);
    assert.equal(report.webxr.drawnViews, 2);
    assert.equal(report.webxr.visibilityInterruptedDuringRun, false);
    r.document.hidden = true; r.document.emit('visibilitychange');
    r.setTime(6600);
    assert.equal(r.report().hiddenDuringRun, true);
    assert.equal(r.report().webxr.visibilityInterruptedDuringRun, false);
    r.xrCallbacks.onVisibility('visible-blurred', 6600);
    r.setTime(6700);
    assert.equal(r.report().webxr.visibilityInterruptedDuringRun, true);
});

test('physical AR exit closes the network and freezes the benchmark while GPU release waits for XR cleanup', async () => {
    const end = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1', end });
    await r.stream();
    r.setTime(7000);
    r.xrCallbacks.onEnded();
    r.xrCallbacks.onEnded();
    assert.equal(r.count('clientClose'), 1);
    assert.equal(r.count('xrEnd'), 1);
    assert.equal(r.count('gpuDestroy'), 0);
    assert.equal(r.count('stageDispose'), 1);
    assert.equal(r.count('rendererDispose'), 1);
    assert.equal(r.xrClient, undefined);
    r.setTime(40000);
    const report = r.report();
    assert.equal(report.complete, false);
    assert.equal(report.elapsedMs, 2000);
    assert.equal(report.sessionStopReason, 'WebXR session ended');
    assert.equal(r.element('disconnectButton').disabled, true);
    end.resolve(); await settle();
    assert.equal(r.count('rendererDispose'), 1);
    assert.equal(r.count('canvasUnconfigure'), 1);
    assert.equal(r.count('gpuDestroy'), 1);
});

test('network failure closes XR once and records a cleanup rejection without losing the original reason', async () => {
    const end = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1', end });
    await r.stream();
    r.clients[0].close('Host disconnected');
    assert.equal(r.count('xrEnd'), 1);
    end.reject(new Error('XR cleanup rejected')); await settle();
    assert.equal(r.count('gpuDestroy'), 1);
    assert.equal(r.report().sessionStopReason, 'Host disconnected');
    assert.equal(r.report().cleanupError, 'XR cleanup rejected');
    r.lost.resolve({ reason: 'destroyed', message: '' }); await settle();
    assert.equal(r.report().sessionStopReason, 'Host disconnected');
    assert.equal(r.count('xrEnd'), 1);
});

test('authoritative reference capture never starts or stops the legacy canvas frame loop', async () => {
    const r = makeRig({ url: 'https://demo.test/network/index.html?capture=20' });
    await r.stream();
    await r.clients[0].callbacks.onPacket(packet(20));
    assert.equal(r.count('capture'), 1);
    assert.equal(r.count('canvasStart'), 0);
    assert.equal(r.count('canvasStop'), 0);
    assert.equal(r.count('xrStart'), 1);
    const download = r.reports.find(item => item.filename === 'client-reference-20.json');
    assert.equal(download.button.disabled, false);
    assert.deepEqual(download.report(), { version: 1, cameraIndex: 0, sequence: 20 });
});

test('tracking loss and hidden XR state replace stale displayed submission rates', async () => {
    const r = makeRig();
    await r.stream();
    r.xrCallbacks.onFrame(500, stereoFrame);
    assert.match(r.element('renderRate').textContent, /2\.0 XR submissions\/s/);
    const lost = { tracked: false, viewCount: 0, drawnViews: 0, submitted: false, viewports: [] };
    r.xrCallbacks.onFrame(1000, lost);
    assert.match(r.element('renderRate').textContent, /0\.0 XR submissions\/s · 0\.0 boid frames\/s/);
    r.xrCallbacks.onVisibility('hidden', 1100);
    assert.equal(r.element('renderRate').textContent, 'XR hidden');
});

test('XR callbacks refresh a stalled decode rate to zero even when tracking is lost', async () => {
    const r = makeRig();
    await r.stream();
    r.setTime(100);
    await r.clients[0].callbacks.onPacket(packet());
    r.xrCallbacks.onFrame(500, stereoFrame);
    assert.equal(r.element('updateRate').textContent, '2.0 decoded packets/s');
    const lost = { tracked: false, viewCount: 0, drawnViews: 0, submitted: false, viewports: [] };
    r.xrCallbacks.onFrame(1000, lost);
    assert.equal(r.element('updateRate').textContent, '0.0 decoded packets/s');
    assert.equal(r.element('packetCount').textContent, '1');
    r.xrCallbacks.onVisibility('hidden', 1100);
    assert.equal(r.element('updateRate').textContent, '—');
});


test('I1 mode defaults on, accepts only explicit 0 or 1, and labels each exported comparison', async () => {
    for (const [suffix, enabled] of [['', true], ['&interpolate=0', false], ['&interpolate=1', true]]) {
        const r = makeRig({ url: `https://demo.test/network/index.html?benchmark=1${suffix}` });
        await r.stream();
        assert.deepEqual(r.events.find(event => event[0] === 'stageCreate'), ['stageCreate', 4, 'controlled shader', enabled]);
        assert.equal(typeof r.xrPrepare, 'function');
        r.xrPrepare(6132);
        assert.deepEqual(r.events.filter(event => event[0] === 'prepareFrame'), [['prepareFrame', 6132]]);
        assert.deepEqual(r.report().interpolation, { enabled, method: 'linear-position', timing: 'decode-completion-interval' });
        assert.equal(r.report().benchmarkVariant, 'b2-webxr-v1');
        assert.deepEqual(r.report().orientation, orientationMetadata(enabled));
        assert.equal(r.count('canvasStart'), 0);
    }
});

test('malformed and duplicate interpolation modes fail before XR, GPU, reports or the socket', async () => {
    for (const value of ['', '2', 'true', '01', '-1', '1%20', '0&interpolate=1', '1&interpolate=1']) {
        const r = makeRig({ url: `https://demo.test/network/index.html?benchmark=1&interpolate=${value}` });
        r.click(); await settle();
        assert.match(r.element('status').textContent, /interpolat/i, value);
        assert.equal(r.count('xrRequest'), 0, value);
        assert.equal(r.count('gpuRequest'), 0, value);
        assert.equal(r.count('socket'), 0, value);
        assert.equal(r.reports.length, 0, value);
    }
});

test('packet processing awaits decode completion without waiting for an interpolation frame', async () => {
    const decode = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1&interpolate=1', decode });
    await r.stream();
    let complete = false;
    r.setTime(6000);
    const pending = r.clients[0].callbacks.onPacket(packet()).then(() => { complete = true; });
    await settle();
    assert.equal(complete, false);
    assert.equal(r.report().decodedPackets, 0);
    decode.resolve();
    await pending;
    assert.equal(complete, true);
    assert.equal(r.report().decodedPackets, 1);
    assert.equal(r.count('prepareFrame'), 0);
});

test('a stage that finishes after AR cancellation releases its interpolation resource without reviving rendering', async () => {
    const opening = deferred();
    const r = makeRig({ stage: opening });
    r.click(); await settle();
    const assigning = r.clients[0].callbacks.onAssignment({ cameraIndex: 0, slotCapacity: 4, expectedClients: 1 });
    await settle();
    assert.equal(r.count('stageCreate'), 1);
    assert.equal(r.renderers.length, 0);
    r.xrCallbacks.onEnded();
    await settle();
    opening.resolve();
    await assigning;
    assert.equal(r.count('interpolationDestroy'), 1);
    assert.equal(r.count('gpuDestroy'), 1);
    assert.equal(r.renderers.length, 0);
    assert.equal(r.xrPrepare, undefined);
    assert.equal(r.count('xrStart'), 0);
});

test('S1 diagnostics can be downloaded before START and after an XR startup rejection', async () => {
    const xr = deferred();
    const r = makeRig({ xr });
    r.click(); await settle();
    const download = r.reports.find(item => item.filename === 'session-diagnostics.json');
    assert.ok(download);
    assert.equal(download.button.disabled, false);
    assert.equal(r.reports.some(item => item.filename === 'network-benchmark.json'), false);
    assert.equal(r.count('socket'), 0);
    assert.equal(download.report().sessionDiagnostics.stop, null);
    xr.reject(new Error('Controlled XR startup failure')); await settle();
    const report = download.report();
    assert.equal(report.sessionStopReason, 'Controlled XR startup failure');
    assert.equal(report.sessionDiagnostics.stop.reason, 'Controlled XR startup failure');
    assert.equal(report.sessionDiagnostics.packets.receivedRaw.count, 0);
    assert.equal(report.benchmarkVariant, 'b2-webxr-v1');
    assert.deepEqual(report.orientation, orientationMetadata(true));
});

test('S1 lifetime decode and XR observations survive a failure during benchmark warmup', async () => {
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1' });
    await r.stream();
    r.setTime(100);
    await r.clients[0].callbacks.onPacket(packet(0));
    r.xrCallbacks.onDiagnostic({ type: 'callback-entered', time: 101 });
    r.xrCallbacks.onDiagnostic({ type: 'tracked-pose', time: 102 });
    r.xrCallbacks.onDiagnostic({ type: 'frame-submitted', time: 103, viewCount: 1, drawnViews: 1 });
    r.xrCallbacks.onFrame(103, { ...stereoFrame, viewCount: 1, drawnViews: 1, viewports: [{ width: 640, height: 480 }] });
    r.setTime(200);
    r.clients[0].close('WebSocket closed (1006)');
    const report = r.report();
    assert.equal(report.elapsedMs, 0);
    assert.equal(report.decodedPackets, 0);
    assert.equal(report.webxr.callbacks, 0);
    assert.equal(report.sessionDiagnostics.packets.decodeCompleted.count, 1);
    assert.equal(report.sessionDiagnostics.webxr.callbacks, 1);
    assert.equal(report.sessionDiagnostics.webxr.boidFrames, 1);
    assert.equal(report.sessionDiagnostics.stop.reason, 'WebSocket closed (1006)');
});

test('S1 keeps later socket details and cleanup errors without replacing the application stop reason', async () => {
    const end = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1', end });
    await r.stream();
    r.setTime(300);
    r.clients[0].close('Client disconnected');
    r.setTime(350);
    r.clients[0].callbacks.onDiagnostic({ type: 'socket-close', time: 350, code: 1006, reason: '', wasClean: false,
        state: { phase: 'closed', queuedPackets: 0, processingPacket: false, processingSequence: null,
            nextExpectedSequence: 0, socketReadyState: 3, socketBufferedBytes: 0 } });
    end.reject(new Error('Controlled cleanup error')); await settle();
    const report = r.report();
    assert.equal(report.sessionStopReason, 'Client disconnected');
    assert.equal(report.sessionDiagnostics.stop.reason, 'Client disconnected');
    assert.equal(report.sessionDiagnostics.elapsedMs, 300);
    assert.equal(report.sessionDiagnostics.transport.socketClose.code, 1006);
    assert.equal(report.sessionDiagnostics.transport.socketClose.wasClean, false);
    assert.equal(report.sessionDiagnostics.cleanupFailure.reason, 'Controlled cleanup error');
    const standalone = r.reports.find(item => item.filename === 'session-diagnostics.json').report();
    assert.deepEqual(standalone.sessionDiagnostics, report.sessionDiagnostics);
});

test('S1 preserves a pending decode at shutdown and does not report late completion as pre-stop success', async () => {
    const decode = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1', decode });
    await r.stream();
    r.setTime(100);
    const pending = r.clients[0].callbacks.onPacket(packet(0));
    await settle();
    r.setTime(200);
    r.clients[0].close('Controlled host disconnect');
    assert.equal(r.report().sessionDiagnostics.packets.decodeInFlight.sequence, 0);
    decode.resolve(); await pending;
    assert.equal(r.report().sessionDiagnostics.packets.decodeCompleted.count, 0);
    assert.equal(r.report().sessionDiagnostics.packets.decodeInFlight.sequence, 0);
});

test('O2 disposal precedes XR cleanup and a cancelled decode cannot add a failure or restart packet work', async () => {
    const decode = deferred(), end = deferred();
    const r = makeRig({ url: 'https://demo.test/network/index.html?benchmark=1', decode, end });
    await r.stream();
    r.setTime(100);
    const pending = r.clients[0].callbacks.onPacket(packet(0));
    await settle();
    r.setTime(200);
    r.xrCallbacks.onEnded();
    assert.equal(r.count('stageDispose'), 1);
    assert.equal(r.count('rendererDispose'), 1);
    assert.equal(r.count('gpuDestroy'), 0);
    decode.reject(new Error('Network stage decode cancelled'));
    await pending;
    await r.clients[0].callbacks.onPacket(packet(1));
    assert.equal(r.count('decode'), 1);
    assert.equal(r.report().sessionStopReason, 'WebXR session ended');
    assert.equal(r.report().sessionDiagnostics.firstFailure, null);
    assert.equal(r.report().sessionDiagnostics.packets.decodeCompleted.count, 0);
    assert.equal(r.report().presentation.variant, 'o2-banked-presentation-v1');
    end.resolve(); await settle();
    assert.equal(r.count('stageDispose'), 1);
    assert.equal(r.count('gpuDestroy'), 1);
});

test('packet UI reads the host camera from the newly completed generation after decoding', async () => {
    const r = makeRig();
    await r.stream();
    r.stage.decode = async () => { r.stage.camera = { aspectRatio: 1.5 }; };
    await r.clients[0].callbacks.onPacket(packet(0));
    assert.match(r.element('cameraProjection').textContent, /aspect 1\.500/);
});
