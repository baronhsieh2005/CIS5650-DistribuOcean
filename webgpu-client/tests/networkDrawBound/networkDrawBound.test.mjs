import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const compiled = name => resolve('.xr-test/o3/client', name);
const { NetworkBoidState } = require(compiled('renderers/networkBoidState.js'));
const { NetworkStage } = require(compiled('stage/networkStage.js'));
const { NetworkDrawDiagnostics } = require(compiled('diagnostics/networkDrawDiagnostics.js'));
const { NetworkBenchmark } = require(compiled('diagnostics/networkDiagnostics.js'));
const { SessionDiagnostics } = require(compiled('diagnostics/sessionDiagnostics.js'));
const { receiveNetworkMessage } = require(compiled('network/packetWire.js'));
const { setNetworkPacketCallback } = require(compiled('network/cudaPacket.js'));
const fixtures = JSON.parse(readFileSync(new URL('../networkCamera/cameraFixtures.json', import.meta.url), 'utf8'));
let camera;
setNetworkPacketCallback(packet => { camera = packet.newBoids.header.camera; });
receiveNetworkMessage(Uint8Array.from(Buffer.from(fixtures[0].wire, 'hex')).buffer, 20000);
assert.ok(camera);

globalThis.GPUBufferUsage = { UNIFORM: 1, COPY_DST: 2, STORAGE: 4, VERTEX: 8, COPY_SRC: 16, MAP_READ: 32 };
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUMapMode = { READ: 1 };

function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

// These tests inspect real control code with a mock GPU. The browser probe executes WGSL.
function makeGpu() {
    const writes = [], dispatches = [], scopes = [], scopeResults = [], fences = [];
    let submissions = 0;
    const device = {
        lost: new Promise(() => {}),
        createBuffer(descriptor) {
            return { descriptor, bytes: new Uint8Array(descriptor.size), mapState: 'unmapped',
                async mapAsync(mode) {
                    assert.equal(mode, GPUMapMode.READ);
                    assert.ok(descriptor.usage & GPUBufferUsage.MAP_READ);
                    assert.equal(this.mapState, 'unmapped');
                    this.mapState = 'mapped';
                },
                getMappedRange(offset = 0, size = descriptor.size - offset) {
                    assert.equal(this.mapState, 'mapped');
                    return this.bytes.buffer.slice(offset, offset + size);
                },
                unmap() { this.mapState = 'unmapped'; },
                destroy() { this.mapState = 'unmapped'; } };
        },
        createBindGroupLayout: descriptor => descriptor,
        createBindGroup: descriptor => descriptor,
        createPipelineLayout: descriptor => descriptor,
        createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
        async createComputePipelineAsync(descriptor) { return descriptor; },
        pushErrorScope(filter) { scopes.push(filter); },
        async popErrorScope() { assert.ok(scopes.length); scopes.pop(); return scopeResults.shift() ?? null; },
        createCommandEncoder() {
            const commands = [];
            return {
                beginComputePass(descriptor) {
                    const command = ['compute', descriptor.label];
                    commands.push(command);
                    return { setPipeline() {}, setBindGroup(index, group) { command[2] = group; }, end() {},
                        dispatchWorkgroups(count) { dispatches.push(count); } };
                },
                copyBufferToBuffer(...args) { commands.push(['copy', ...args]); },
                clearBuffer(buffer, offset = 0, size = buffer.descriptor.size - offset) {
                    commands.push(['clear', buffer, offset, size]);
                },
                finish: () => commands,
            };
        },
        queue: {
            writeBuffer(...args) {
                writes.push(args);
                const [buffer, offset, data] = args;
                buffer.bytes.set(new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength), offset);
            },
            submit(commandBuffers) {
                ++submissions;
                for (const command of commandBuffers.flat()) {
                    if (command[0] === 'compute' && command[1] === 'copy next packet state to previous state') {
                        // Model only the layout witness, not shader decoding or position correctness.
                        const status = command[2].entries.find(entry => entry.binding === 6).resource.buffer;
                        new Uint32Array(status.bytes.buffer)[15] = 0x494e4932;
                    } else if (command[0] === 'copy') {
                        const [, source, sourceOffset, destination, destinationOffset, size] = command;
                        destination.bytes.set(source.bytes.subarray(sourceOffset, sourceOffset + size), destinationOffset);
                    } else if (command[0] === 'clear') {
                        const [, buffer, offset, size] = command;
                        buffer.bytes.fill(0, offset, offset + size);
                    }
                }
            },
            onSubmittedWorkDone() { const fence = deferred(); fences.push(fence); return fence.promise; },
        },
    };
    return { device, writes, dispatches, scopes, scopeResults, fences, submissions: () => submissions };
}

function makeDecoder() {
    const gpu = makeGpu();
    const state = new NetworkBoidState(gpu.device, 257);
    state.setComputePipelines({ copyNextToPrevious: {}, applyUpdates: {}, applyNewBoids: {} });
    return { ...gpu, state };
}

function packet(sequence, prefix, slots = [], offset = 0) {
    const updates = new Uint8Array(prefix * 6).fill(255);
    const backing = new Uint8Array(offset + slots.length * 6 + 3).fill(255);
    const additions = backing.subarray(offset, offset + slots.length * 6);
    const records = new DataView(additions.buffer, additions.byteOffset, additions.byteLength);
    slots.forEach((slot, index) => {
        records.setUint16(index * 6, slot, true);
        records.setUint8(index * 6 + 2, 128);
        records.setUint8(index * 6 + 3, 128);
        records.setUint16(index * 6 + 4, 32768, true);
    });
    return { update: { header: { sequence, byteLength: updates.length }, bytes: updates },
        newBoids: { header: { sequence, byteLength: additions.length, camera }, bytes: additions } };
}

test('both new-slot encodings reject out-of-prefix destinations before camera or GPU mutation', () => {
    for (const mode of [0, 0x8000]) {
        for (const slot of [1, 9, 257, 32767]) {
            const r = makeDecoder();
            let cameraWrites = 0;
            assert.throws(() => r.state.compute(packet(0, 1, [mode | slot], 5), () => { ++cameraWrites; }),
                /outside the update slot prefix/);
            assert.equal(cameraWrites, 0);
            assert.equal(r.writes.length, 0);
            assert.equal(r.submissions(), 0);
            assert.deepEqual(r.dispatches, []);
            assert.throws(() => r.state.compute(packet(0, 1, [0])), /fresh session/);
        }
    }
});

test('masked sparse destinations and offset views return the exclusive prefix while maintenance stays capacity-wide', async () => {
    const r = makeDecoder();
    let beforeComputeCalls = 0;
    assert.equal(r.state.compute(packet(0, 257, [0, 0x8100], 5), () => { ++beforeComputeCalls; }), 257);
    await r.state.validateDecode();
    assert.equal(beforeComputeCalls, 1);
    assert.equal(r.state.compute(packet(1, 2)), 2);
    await r.state.validateDecode();
    assert.equal(r.state.compute(packet(2, 0)), 0);
    await r.state.validateDecode();
    assert.equal(r.state.nextState.descriptor.size, 257 * 32);
    assert.equal(r.state.previousState.descriptor.size, 257 * 32);
    assert.deepEqual(r.dispatches, [2, 2, 1, 2, 1, 0, 2, 0, 0]);
    assert.equal(r.submissions(), 3);
});

test('a camera callback failure is propagated without uploading or submitting a partially prepared packet', () => {
    const r = makeDecoder();
    assert.throws(() => r.state.compute(packet(0, 1, [0]), () => { throw new Error('camera failure'); }), /camera failure/);
    assert.equal(r.writes.length, 0);
    assert.equal(r.submissions(), 0);
});

test('a cached successful validation cannot conceal a later packet preflight failure', async () => {
    const r = makeDecoder();
    r.state.compute(packet(0, 1, [0]));
    await r.state.validateDecode();
    assert.throws(() => r.state.compute(packet(1, 1, [1])), /outside the update slot prefix/);
    await assert.rejects(r.state.validateDecode(), /fresh session/);
    r.state.destroy();
});

test('completed prefix publication waits for the queue, GPU scopes and I1 completion across shrink, empty and growth', async t => {
    const r = makeGpu();
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder shader');
    assert.deepEqual(stage.drawState, { status: 'unpublished', drawBound: 0, slotCapacity: 257, completedSequence: null,
        decodingSequence: null, presentationBank: null });
    assert.equal(stage.renderable, false);
    const prefixes = [8, 2, 0, 257, 1];
    let previous = 0;
    for (const [sequence, prefix] of prefixes.entries()) {
        const scopesFinished = deferred();
        r.scopeResults.push(scopesFinished.promise);
        const pending = stage.decode(packet(sequence, prefix, prefix ? [prefix - 1] : []));
        assert.deepEqual(stage.drawState, { status: sequence ? (previous ? 'ready' : 'empty') : 'unpublished',
            drawBound: previous, slotCapacity: 257, completedSequence: sequence ? sequence - 1 : null,
            decodingSequence: sequence, presentationBank: sequence ? (sequence - 1) % 2 : null });
        assert.equal(stage.renderable, sequence > 0);
        r.fences[sequence].resolve();
        await new Promise(setImmediate);
        assert.equal(stage.drawCount, previous);
        assert.equal(stage.renderable, sequence > 0);
        now += 100;
        scopesFinished.resolve(null);
        await pending;
        assert.equal(stage.drawCount, prefix);
        assert.deepEqual(stage.drawState, { status: prefix ? 'ready' : 'empty', drawBound: prefix, slotCapacity: 257,
            completedSequence: sequence, decodingSequence: null, presentationBank: sequence % 2 });
        assert.equal(stage.renderable, true);
        assert.equal(stage.slotCapacity, 257);
        assert.equal(stage.interpolation.factor(now + 50), sequence ? 0.5 : 1);
        previous = prefix;
    }
    assert.equal(r.scopes.length, 0);
    assert.equal(r.submissions(), prefixes.length);
});

test('an empty first packet publishes a valid zero bound with I1 disabled', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder shader', false);
    const pending = stage.decode(packet(0, 0));
    r.fences[0].resolve();
    await pending;
    assert.equal(stage.renderable, true);
    assert.equal(stage.drawCount, 0);
    assert.equal(stage.drawState.status, 'empty');
    assert.equal(stage.drawState.completedSequence, 0);
    assert.equal(stage.interpolation.enabled, false);
    assert.equal(stage.interpolation.factor(100000), 1);
});

test('queue, GPU validation and I1 completion failures retain the previous bound and keep drawing disabled', async () => {
    for (const failure of ['queue', 'validation', 'interpolation']) {
        const r = makeGpu();
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder shader');
        const first = stage.decode(packet(0, 8, [7]));
        r.fences[0].resolve(); await first;
        if (failure === 'validation') r.scopeResults.push({ message: 'controlled failure' });
        const second = stage.decode(packet(1, 2, [1]));
        const rejection = assert.rejects(second, /controlled failure/);
        if (failure === 'queue') r.fences[1].reject(new Error('controlled failure'));
        else {
            if (failure === 'interpolation') stage.interpolation.complete = () => { throw new Error('controlled failure'); };
            r.fences[1].resolve();
        }
        await rejection;
        assert.equal(stage.renderable, false);
        assert.deepEqual(stage.drawState, { status: 'failed', drawBound: 8, slotCapacity: 257, completedSequence: 0,
            decodingSequence: null, presentationBank: 0 });
        assert.equal(r.scopes.length, 0);
        if (failure !== 'interpolation') {
            await assert.rejects(stage.boids.validateDecode(), /fresh session/);
            assert.throws(() => stage.boids.compute(packet(2, 1, [0])), /fresh session/);
        }
    }
});

test('direct stage callers cannot bypass new destination validation or update the camera first', async () => {
    for (const mode of [0, 0x8000]) {
        const r = makeGpu();
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder shader');
        const first = stage.decode(packet(0, 8, [7]));
        r.fences[0].resolve(); await first;
        const beforeWrites = r.writes.length;
        const invalid = packet(1, 1, [mode | 7]);
        invalid.newBoids.header.camera = { ...camera, inverseProjView: new Float32Array(16) };
        await assert.rejects(stage.decode(invalid), /outside the update slot prefix/);
        assert.equal(r.writes.length, beforeWrites);
        assert.equal(r.submissions(), 1);
        assert.equal(r.fences.length, 1);
        assert.deepEqual(stage.drawState, { status: 'failed', drawBound: 8, slotCapacity: 257, completedSequence: 0,
            decodingSequence: null, presentationBank: 0 });
    }
});

function drawState(status, drawBound, completedSequence = status === 'unpublished' ? null : 0) {
    return { status, drawBound, slotCapacity: 257, completedSequence };
}

test('draw metrics distinguish empty, decoding and unpublished frames without calling the prefix a live count', () => {
    const d = new NetworkDrawDiagnostics();
    d.observe(drawState('unpublished', 0), 0, 1);
    d.observe(drawState('ready', 8), 2, 2);
    d.observe(drawState('decoding', 8), 0, 1);
    d.observe(drawState('empty', 0), 0, 1);
    d.observe(drawState('failed', 8), 0, 1);
    d.observe(drawState('disposed', 8), 0, 1);
    d.observe(drawState('ready', 8), 0, 0);
    d.observe(undefined, 0, 1);
    const report = d.report();
    assert.equal(report.variant, 'o3-slot-prefix-v1');
    assert.equal(report.boundMeaning, 'completed update slot prefix');
    assert.equal(report.observedSubmissions, 7);
    assert.equal(report.publishedSubmissions, 6);
    assert.equal(report.slotCapacity, 257);
    assert.equal(report.lastCompletedBound, 8);
    assert.equal(report.minCompletedBound, 0);
    assert.equal(report.maxCompletedBound, 8);
    assert.equal(report.meanCompletedBound, 40 / 6);
    assert.equal(report.requestedInstances, 16);
    assert.deepEqual(report.clearOnlyByReason, { unpublished: 1, decoding: 1, empty: 1, failed: 1,
        disposed: 1, noViews: 1, unknown: 1 });
    report.clearOnlyByReason.empty = 999;
    assert.equal(d.report().clearOnlyByReason.empty, 1);
});

test('first decode placeholder bounds do not enter completed statistics but an empty completed packet does', () => {
    const d = new NetworkDrawDiagnostics();
    d.observe(drawState('unpublished', 0), 0, 1);
    d.observe(drawState('decoding', 0, null), 0, 1);
    const pending = d.report();
    assert.equal(pending.observedSubmissions, 2);
    assert.equal(pending.publishedSubmissions, 0);
    assert.equal(pending.lastCompletedSequence, null);
    for (const name of ['lastCompletedBound', 'minCompletedBound', 'maxCompletedBound', 'meanCompletedBound']) {
        assert.equal(pending[name], null);
    }
    d.observe(drawState('empty', 0, 0), 0, 1);
    const completed = d.report();
    assert.equal(completed.observedSubmissions, 3);
    assert.equal(completed.publishedSubmissions, 1);
    assert.equal(completed.lastCompletedSequence, 0);
    for (const name of ['lastCompletedBound', 'minCompletedBound', 'maxCompletedBound', 'meanCompletedBound']) {
        assert.equal(completed[name], 0);
    }
    assert.equal(completed.clearOnlyByReason.unpublished, 1);
    assert.equal(completed.clearOnlyByReason.decoding, 1);
    assert.equal(completed.clearOnlyByReason.empty, 1);
});

test('invalid draw observations cannot alter draw-bound counters', () => {
    for (const [state, drawn, views] of [[drawState('ready', 0), 1, 1], [drawState('empty', 1), 0, 1],
        [drawState('decoding', 8), 1, 1], [drawState('ready', 258), 1, 1], [drawState('ready', 8.5), 1, 1],
        [drawState('ready', 8), 2, 1], [drawState('ready', 8), 0, -1]]) {
        const d = new NetworkDrawDiagnostics();
        const before = d.report();
        assert.throws(() => d.observe(state, drawn, views), RangeError);
        assert.deepEqual(d.report(), before);
    }
});

test('benchmark and S1 use their existing windows and count zero-prefix submissions as clear-only', () => {
    const benchmark = new NetworkBenchmark(100, 1000);
    const session = new SessionDiagnostics(0);
    benchmark.start(0, false);
    function frame(time, state, drawnViews) {
        const stats = { tracked: true, viewCount: 1, drawnViews, submitted: true,
            viewports: [{ width: 1080, height: 2340 }], drawState: state };
        benchmark.xrFrame(time, stats);
        session.xrEvent({ type: 'frame-submitted', time, viewCount: 1, drawnViews, drawState: state });
    }
    frame(50, drawState('unpublished', 0), 0);
    frame(100, drawState('empty', 0), 0);
    frame(200, drawState('ready', 8), 1);
    frame(300, drawState('decoding', 8), 0);
    benchmark.stop(400);
    session.stop('manual exit', 400);
    frame(500, drawState('ready', 257), 1);
    const b = benchmark.report(1000).webxr;
    const s = session.report(1000).webxr;
    assert.equal(b.boidFrames, 1);
    assert.equal(b.drawnViews, 1);
    assert.equal(b.draw.observedSubmissions, 3);
    assert.equal(b.draw.requestedInstances, 8);
    assert.equal(b.draw.clearOnlyByReason.empty, 1);
    assert.equal(b.draw.clearOnlyByReason.decoding, 1);
    assert.equal(b.draw.clearOnlyByReason.unpublished, 0);
    assert.equal(s.submissions, 4);
    assert.equal(s.boidFrames, 1);
    assert.equal(s.clearOnlySubmissions, 3);
    assert.equal(s.draw.observedSubmissions, 4);
    assert.equal(s.draw.requestedInstances, 8);
    assert.equal(s.draw.clearOnlyByReason.unpublished, 1);
    assert.equal(s.draw.clearOnlyByReason.empty, 1);
    assert.equal(s.draw.clearOnlyByReason.decoding, 1);
});
