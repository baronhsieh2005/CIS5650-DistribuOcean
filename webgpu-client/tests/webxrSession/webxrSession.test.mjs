import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { afterEach, test } from 'node:test';

const require = createRequire(import.meta.url);
const entry = resolve('.xr-test/client/webxr/startup.js');
const originalGlobals = new Map(['navigator', 'performance', 'XRGPUBinding'].map(name =>
    [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
const rigs = [];

function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

function setGlobal(name, value) {
    Object.defineProperty(globalThis, name, { configurable: true, value });
}

async function flush() {
    await Promise.resolve();
    await Promise.resolve();
    await Promise.resolve();
}

function makePose(viewCount = 1) {
    const identity = () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    return {
        transform: { position: { x: 1, y: 2, z: 3 }, orientation: { x: 0, y: 0, z: 0, w: 1 } },
        emulatedPosition: false,
        views: Array.from({ length: viewCount }, (_, index) => ({
            projectionMatrix: identity(),
            transform: { matrix: identity(), inverse: { matrix: identity() } },
            viewport: { x: index * 640, y: 0, width: 640, height: 480 },
        })),
    };
}

function makeRig(options = {}) {
    const events = [];
    const listeners = new Map();
    const frames = new Map();
    const fences = [];
    let nextFrame = 0;
    let now = 0;
    let endCalls = 0;
    let bindingCalls = 0;
    let requestCalls = 0;
    let referenceCalls = 0;
    const space = { getOffsetReferenceSpace: () => space };
    const session = {
        visibilityState: 'visible',
        requestReferenceSpace(type) {
            assert.equal(type, 'local');
            ++referenceCalls;
            return options.reference?.promise ?? Promise.resolve(space);
        },
        requestAnimationFrame(callback) { frames.set(++nextFrame, callback); return nextFrame; },
        cancelAnimationFrame(id) { frames.delete(id); },
        addEventListener(type, callback) {
            if (!listeners.has(type)) listeners.set(type, new Set());
            listeners.get(type).add(callback);
        },
        removeEventListener(type, callback) { listeners.get(type)?.delete(callback); },
        updateRenderState(state) { events.push(['renderState', state]); },
        async end() { ++endCalls; emit('end'); await options.end?.promise; },
    };
    function emit(type) {
        for (const callback of [...(listeners.get(type) ?? [])]) callback({ type });
    }
    const device = {
        createCommandEncoder() {
            events.push(['encoder']);
            return {
                beginRenderPass(descriptor) {
                    events.push(['pass', descriptor]);
                    return {
                        setViewport(...values) { events.push(['viewport', ...values]); },
                        end() { events.push(['endPass']); },
                    };
                },
                finish() { events.push(['finish']); return {}; },
            };
        },
        queue: {
            submit(commands) { events.push(['submit', commands]); },
            onSubmittedWorkDone() { const fence = deferred(); fences.push(fence); return fence.promise; },
        },
    };
    setGlobal('navigator', options.noXR ? {} : { xr: {
        requestSession(mode, features) {
            ++requestCalls;
            assert.equal(mode, 'immersive-ar');
            assert.deepEqual(features, { requiredFeatures: ['webgpu'] });
            return options.request?.promise ?? Promise.resolve(session);
        },
    } });
    setGlobal('performance', { now: () => now });
    setGlobal('XRGPUBinding', class {
        constructor(boundSession, boundDevice) {
            ++bindingCalls;
            assert.equal(boundSession, session);
            assert.equal(boundDevice, device);
        }
        getPreferredColorFormat() { return 'rgba8unorm'; }
        createProjectionLayer(descriptor) { events.push(['layer', descriptor]); return {}; }
        getViewSubImage(_layer, view) {
            const texture = { createView: descriptor => ({ descriptor }) };
            return { colorTexture: texture, depthStencilTexture: texture,
                getViewDescriptor: () => ({ dimension: '2d' }), viewport: view.viewport };
        }
    });
    delete require.cache[entry];
    const api = require(entry);
    const rig = {
        api, device, session, events, frames, fences, emit,
        count: name => events.filter(event => event[0] === name).length,
        get requestCalls() { return requestCalls; },
        get referenceCalls() { return referenceCalls; },
        get endCalls() { return endCalls; },
        get bindingCalls() { return bindingCalls; },
        setTime(time) { now = time; },
        tick(time, pose = makePose(), observedTime = time) {
            now = observedTime;
            const pending = [...frames.values()];
            frames.clear();
            for (const callback of pending) callback(time, { getViewerPose: () => pose });
        },
        async initialize(callbacks = {}, draw = () => true, prepareFrame) {
            await api.webxrStartup(callbacks);
            await api.webxrLinkDevice(device);
            api.linkXRRenderer(draw, prepareFrame);
        },
    };
    rigs.push(rig);
    return rig;
}

afterEach(async () => {
    for (const rig of rigs.splice(0)) await rig.api.endXR().catch(() => {});
    for (const [name, descriptor] of originalGlobals) {
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else delete globalThis[name];
    }
});

test('S1 observes acquisition before reference-space setup finishes', async () => {
    const reference = deferred();
    const r = makeRig({ reference });
    const observations = [];
    const startup = r.api.webxrStartup({ onDiagnostic: event => observations.push(event) });
    await flush();
    assert.deepEqual(observations.map(event => event.type), ['session-acquired']);
    reference.resolve({ getOffsetReferenceSpace() { return this; } });
    await startup;
    await r.api.webxrLinkDevice(r.device);
    assert.deepEqual(observations.map(event => event.type),
        ['session-acquired', 'reference-space-acquired', 'layer-configured']);
});

test('S1 observes the first tracked callback before a pose-send failure prevents submission', async () => {
    const r = makeRig();
    const observations = [], failures = [];
    await r.initialize({ onDiagnostic: event => observations.push(event), onFailure: error => failures.push(error.message) });
    r.api.webxrLinkClient({ sendCameraPose() { throw new Error('Controlled pose send failure'); } });
    r.api.startXRRendering();
    r.tick(60);
    assert.deepEqual(observations.slice(-3).map(event => event.type),
        ['animation-requested', 'callback-entered', 'tracked-pose']);
    assert.deepEqual(failures, ['Controlled pose send failure']);
    assert.equal(r.count('submit'), 0);
    assert.equal(r.fences.length, 0);
});

test('S1 distinguishes untracked, clear-only and boid frames without adding queue fences', async () => {
    const r = makeRig();
    const observations = [];
    let renderable = false;
    await r.initialize({ onDiagnostic: event => observations.push(event) }, () => renderable);
    r.api.startXRRendering();
    r.tick(10, null);
    r.tick(20);
    renderable = true;
    r.tick(30, makePose(2));
    assert.equal(observations.filter(event => event.type === 'callback-entered').length, 3);
    assert.equal(observations.filter(event => event.type === 'untracked-pose').length, 1);
    assert.deepEqual(observations.filter(event => event.type === 'frame-submitted').map(event =>
        [event.viewCount, event.drawnViews]), [[1, 0], [2, 2]]);
    assert.equal(r.count('submit'), 2);
    assert.equal(r.fences.length, 0);
});

test('a throwing S1 observer cannot end XR or prevent drawing', async () => {
    const r = makeRig();
    const failures = [];
    await r.initialize({ onDiagnostic() { throw new Error('Diagnostic observer failure'); },
        onFailure: error => failures.push(error) });
    r.api.startXRRendering();
    r.tick(60);
    assert.equal(r.count('submit'), 1);
    assert.equal(r.endCalls, 0);
    assert.equal(r.frames.size, 1);
    assert.deepEqual(failures, []);
});

test('AR startup requires WebXR and preserves the click-synchronous session request', async () => {
    const absent = makeRig({ noXR: true });
    await assert.rejects(absent.api.webxrStartup(), /WebXR|AR/);
    const request = deferred();
    const r = makeRig({ request });
    const opening = r.api.webxrStartup();
    assert.equal(r.requestCalls, 1);
    assert.equal(r.referenceCalls, 0);
    await assert.rejects(r.api.webxrStartup());
    assert.equal(r.requestCalls, 1);
    request.resolve(r.session);
    await opening;
});

test('START owns one XR frame chain and stereo views count as one submitted/completed frame', async () => {
    const r = makeRig();
    const observations = [], stats = [], drawn = [];
    await r.initialize({ onFrame: (time, frame) => stats.push([time, frame]),
        onFrameEvent: (event, time) => observations.push([event, time]) },
    (_pass, _view, index) => { drawn.push(index); return true; });
    assert.equal(r.frames.size, 0);
    r.api.startXRRendering();
    r.api.startXRRendering();
    assert.equal(r.frames.size, 1);
    r.tick(100, makePose(2));
    assert.equal(r.frames.size, 1);
    assert.deepEqual(drawn, [0, 1]);
    assert.equal(r.count('pass'), 2);
    assert.equal(r.count('submit'), 1);
    assert.deepEqual(observations, [['submit', 100]]);
    assert.deepEqual(stats, [[100, { tracked: true, viewCount: 2, drawnViews: 2, submitted: true,
        viewports: [{ width: 640, height: 480 }, { width: 640, height: 480 }], drawState: undefined }]]);
    assert.equal(r.fences.length, 1);
    r.setTime(107);
    r.fences[0].resolve();
    await flush();
    assert.deepEqual(observations, [['submit', 100], ['complete', 107]]);
});

test('null tracking poses produce observations without submissions or completion fences', async () => {
    const r = makeRig();
    const stats = [];
    await r.initialize({ onFrame: (time, frame) => stats.push([time, frame]), onFrameEvent() {} });
    r.api.startXRRendering();
    r.tick(100, null);
    assert.equal(r.count('encoder'), 0);
    assert.equal(r.count('submit'), 0);
    assert.equal(r.fences.length, 0);
    assert.deepEqual(stats, [[100, { tracked: false, viewCount: 0, drawnViews: 0, submitted: false,
        viewports: [], drawState: undefined }]]);
    r.tick(116);
    r.tick(132, null);
    assert.equal(r.count('submit'), 1);
    assert.equal(stats[2][1].tracked, false);
    assert.equal(stats[2][1].submitted, false);
});

test('clear-only submissions are distinct from frames containing boid draws', async () => {
    const r = makeRig();
    const stats = [];
    await r.initialize({ onFrame: (_time, frame) => stats.push(frame) }, () => false);
    r.api.startXRRendering();
    r.tick(100, makePose(2));
    assert.equal(r.count('submit'), 1);
    assert.deepEqual(stats, [{ tracked: true, viewCount: 2, drawnViews: 0, submitted: true,
        viewports: [{ width: 640, height: 480 }, { width: 640, height: 480 }], drawState: undefined }]);
    assert.equal(r.fences.length, 0);
});

test('one completed draw snapshot reaches both diagnostics for every submitted XR frame', async () => {
    const r = makeRig();
    const frames = [], submissions = [], snapshots = [];
    let status = 'decoding';
    let bound = 8;
    await r.initialize({ onFrame: (_time, frame) => frames.push(frame),
        onDiagnostic: event => { if (event.type === 'frame-submitted') submissions.push(event); } },
    () => status === 'ready', () => {
        const snapshot = { status, drawBound: bound, slotCapacity: 257, completedSequence: 0 };
        snapshots.push(snapshot);
        return snapshot;
    });
    r.api.startXRRendering();
    r.tick(10, null);
    r.tick(20, makePose(2));
    status = 'empty'; bound = 0;
    r.tick(30, makePose(2));
    status = 'ready'; bound = 17;
    r.tick(40, makePose(2));
    assert.equal(snapshots.length, 3);
    assert.equal(submissions.length, 3);
    assert.deepEqual(submissions.map(event => event.drawnViews), [0, 0, 2]);
    for (let i = 0; i < snapshots.length; ++i) {
        assert.equal(frames[i + 1].drawState, snapshots[i]);
        assert.equal(submissions[i].drawState, snapshots[i]);
    }
    assert.equal(frames[0].drawState, undefined);
    assert.equal(r.fences.length, 0);
});

test('visibility events preserve XR state and stop after programmatic cleanup', async () => {
    const r = makeRig();
    const states = [], ended = [];
    await r.initialize({ onVisibility: (state, time) => states.push([state, time]), onEnded: () => ended.push('end') });
    assert.deepEqual(states, [['visible', 0]]);
    r.setTime(50); r.session.visibilityState = 'visible-blurred'; r.emit('visibilitychange');
    r.setTime(100); r.session.visibilityState = 'hidden'; r.emit('visibilitychange');
    r.setTime(150); r.session.visibilityState = 'visible'; r.emit('visibilitychange');
    assert.deepEqual(states, [['visible', 0], ['visible-blurred', 50], ['hidden', 100], ['visible', 150]]);
    await r.api.endXR();
    r.session.visibilityState = 'hidden'; r.emit('visibilitychange');
    assert.equal(states.length, 4);
    assert.deepEqual(ended, []);
});

test('physical XR end notifies the application once and ignores stale frames and completions', async () => {
    const r = makeRig();
    const events = [], ended = [];
    await r.initialize({ onFrameEvent: event => events.push(event), onEnded: () => ended.push('end') });
    r.api.startXRRendering();
    r.tick(100);
    r.emit('end');
    r.emit('end');
    assert.deepEqual(ended, ['end']);
    r.fences[0].resolve(); await flush();
    r.tick(116);
    assert.throws(() => r.api.startXRRendering(), /not ready/);
    r.tick(132);
    assert.deepEqual(events, ['submit']);
    assert.equal(r.count('submit'), 1);
    assert.throws(() => r.api.getXRColorFormat(), /not ready/);
});

test('cleanup during a pending session request closes the late session without initializing it', async () => {
    const request = deferred();
    const r = makeRig({ request });
    const opening = r.api.webxrStartup();
    const rejected = assert.rejects(opening);
    await r.api.endXR();
    assert.equal(r.endCalls, 0);
    request.resolve(r.session);
    await rejected;
    assert.equal(r.endCalls, 1);
    assert.equal(r.referenceCalls, 0);
    assert.equal(r.bindingCalls, 0);
    assert.throws(() => r.api.getXRColorFormat(), /not ready/);
});

test('cleanup during reference-space creation cannot revive the session', async () => {
    const reference = deferred();
    const r = makeRig({ reference });
    const opening = r.api.webxrStartup();
    const rejected = assert.rejects(opening);
    await flush();
    assert.equal(r.referenceCalls, 1);
    await r.api.endXR();
    reference.resolve({ getOffsetReferenceSpace() { return this; } });
    await rejected;
    assert.equal(r.endCalls, 1);
    assert.equal(r.bindingCalls, 0);
    assert.throws(() => r.api.getXRColorFormat(), /not ready/);
});

test('reference-space rejection closes the already acquired XR session', async () => {
    const reference = deferred();
    const r = makeRig({ reference });
    const opening = r.api.webxrStartup();
    const rejected = assert.rejects(opening, /reference denied/);
    reference.reject(new Error('reference denied'));
    await rejected;
    assert.equal(r.endCalls, 1);
    assert.equal(r.bindingCalls, 0);
});

test('render failure reports once and invalidates subsequent frames', async () => {
    const r = makeRig();
    const failures = [], ended = [];
    await r.initialize({ onFailure: error => failures.push(error.message), onEnded: () => ended.push('end') },
        () => { throw new Error('draw failed'); });
    r.api.startXRRendering();
    r.tick(100);
    await flush();
    r.tick(116);
    assert.deepEqual(failures, ['draw failed']);
    assert.deepEqual(ended, []);
    assert.equal(r.count('submit'), 0);
    assert.equal(r.endCalls, 1);
});

test('a rejected next-frame scheduling call stops XR and reports the error once', async () => {
    const r = makeRig();
    const failures = [];
    await r.initialize({ onFailure: error => failures.push(error.message) });
    r.api.startXRRendering();
    r.session.requestAnimationFrame = () => { throw new Error('XR scheduling failed'); };
    r.tick(100);
    await flush();
    r.tick(116);
    assert.deepEqual(failures, ['XR scheduling failed']);
    assert.equal(r.count('submit'), 0);
    assert.equal(r.endCalls, 1);
});

test('concurrent cleanup waits for the same session-end operation', async () => {
    const end = deferred();
    const r = makeRig({ end });
    await r.initialize();
    let firstDone = false, secondDone = false;
    const first = r.api.endXR().then(() => { firstDone = true; });
    const second = r.api.endXR().then(() => { secondDone = true; });
    try {
        await flush();
        assert.equal(r.endCalls, 1);
        assert.equal(firstDone, false);
        assert.equal(secondDone, false);
        await assert.rejects(r.api.webxrStartup(), /ending/);
    } finally {
        end.resolve();
        await Promise.all([first, second]);
    }
    assert.equal(firstDone, true);
    assert.equal(secondDone, true);
    await r.api.endXR();
    assert.equal(r.endCalls, 1);
});

test('queue failure reports once, while a late rejection after cleanup is ignored', async () => {
    const active = makeRig();
    const failures = [];
    await active.initialize({ onFrameEvent() {}, onFailure: error => failures.push(error.message) });
    active.api.startXRRendering(); active.tick(100);
    active.fences[0].reject(new Error('queue failed'));
    await flush();
    active.tick(116);
    assert.deepEqual(failures, ['queue failed']);
    assert.equal(active.count('submit'), 1);
    assert.equal(active.endCalls, 1);
    const closed = makeRig();
    await closed.initialize({ onFrameEvent() {}, onFailure: error => failures.push(error.message) });
    closed.api.startXRRendering(); closed.tick(100);
    await closed.api.endXR();
    closed.fences[0].reject(new Error('device destroyed'));
    await flush();
    assert.deepEqual(failures, ['queue failed']);
});

test('pose forwarding retains simulation-unit scaling and is inactive after cleanup', async () => {
    const r = makeRig();
    const poses = [];
    await r.initialize();
    r.api.webxrLinkClient({ sendCameraPose: pose => poses.push(pose) });
    r.api.startXRRendering();
    r.tick(50); r.tick(66); r.tick(100);
    assert.equal(poses.length, 2);
    assert.deepEqual(poses[0].transform.position, { x: 10, y: 20, z: 30 });
    assert.deepEqual(poses[0].transform.orientation, { x: 0, y: 0, z: 0, w: 1 });
    await r.api.endXR();
    r.tick(150);
    assert.equal(poses.length, 2);
});


test('tracked XR frames prepare once from the client clock before every current view draws', async () => {
    const r = makeRig();
    let prepared;
    const draws = [];
    await r.initialize({}, (_pass, view, index) => {
        draws.push({ index, time: prepared, view });
        r.events.push(['drawPrepared', index]);
        r.setTime(150 + index);
        return true;
    }, time => {
        prepared = time;
        r.events.push(['prepare', time]);
    });
    const pose = makePose(2);
    r.api.startXRRendering();
    r.tick(100, pose, 123);
    assert.deepEqual(r.events.filter(event => event[0] === 'prepare'), [['prepare', 123]]);
    assert.deepEqual(draws, [{ index: 0, time: 123, view: pose.views[0] }, { index: 1, time: 123, view: pose.views[1] }]);
    assert.ok(r.events.findIndex(event => event[0] === 'prepare') < r.events.findIndex(event => event[0] === 'encoder'));
    assert.ok(r.events.findIndex(event => event[0] === 'prepare') < r.events.findIndex(event => event[0] === 'drawPrepared'));
    assert.equal(r.count('submit'), 1);
});

test('initial and later tracking gaps never prepare interpolation', async () => {
    const r = makeRig();
    const preparations = [];
    await r.initialize({}, () => true, time => preparations.push(time));
    r.api.startXRRendering();
    r.tick(100, null);
    assert.deepEqual(preparations, []);
    r.tick(116);
    r.tick(132, null);
    assert.deepEqual(preparations, [116]);
    assert.equal(r.count('submit'), 1);
});

test('XR teardown discards frame preparation and drawing callbacks before a fresh session', async () => {
    const r = makeRig();
    const preparations = [], draws = [];
    await r.initialize({}, (_pass, _view, index) => { draws.push(index); return true; }, time => preparations.push(time));
    r.api.startXRRendering();
    r.tick(100);
    await r.api.endXR();
    r.tick(116);
    assert.deepEqual(preparations, [100]);
    assert.deepEqual(draws, [0]);
    await r.api.webxrStartup();
    await r.api.webxrLinkDevice(r.device);
    r.api.startXRRendering();
    r.tick(200);
    assert.deepEqual(preparations, [100]);
    assert.deepEqual(draws, [0]);
    assert.equal(r.count('submit'), 2);
});

test('frame-preparation failure closes XR once before encoding or submitting a frame', async () => {
    const r = makeRig();
    const failures = [];
    await r.initialize({ onFailure: error => failures.push(error.message) }, () => true,
        () => { throw new Error('interpolation preparation failed'); });
    r.api.startXRRendering();
    r.tick(100);
    await flush();
    r.tick(116);
    assert.deepEqual(failures, ['interpolation preparation failed']);
    assert.equal(r.count('encoder'), 0);
    assert.equal(r.count('submit'), 0);
    assert.equal(r.endCalls, 1);
});
