import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const compiled = name => resolve('.xr-test/o2/client', name);
const shadersPath = require.resolve(compiled('shaders/shaders.js'));
require.cache[shadersPath] = { id: shadersPath, filename: shadersPath, loaded: true, exports: {
    // Recording mocks verify ownership and submission order; browser probes execute production WGSL.
    boidRenderSrc: 'controlled local shader', networkBoidRenderSrc: 'controlled network shader',
} };
const { NetworkStage } = require(compiled('stage/networkStage.js'));
const { NetworkRenderer } = require(compiled('renderers/networkRenderer.js'));
const { NetworkPresentation } = require(compiled('renderers/networkPresentation.js'));
const { NetworkBoidState } = require(compiled('renderers/networkBoidState.js'));
const { NetworkCamera } = require(compiled('stage/networkCamera.js'));
const { NetworkInterpolation } = require(compiled('stage/networkInterpolation.js'));
const { NetworkDrawDiagnostics } = require(compiled('diagnostics/networkDrawDiagnostics.js'));
const { receiveNetworkMessage } = require(compiled('network/packetWire.js'));
const { setNetworkPacketCallback } = require(compiled('network/cudaPacket.js'));
const fixtures = JSON.parse(readFileSync(new URL('../networkCamera/cameraFixtures.json', import.meta.url), 'utf8'));
let camera;
setNetworkPacketCallback(packet => { camera = packet.newBoids.header.camera; });
receiveNetworkMessage(Uint8Array.from(Buffer.from(fixtures[0].wire, 'hex')).buffer, 20000);

globalThis.GPUBufferUsage = { UNIFORM: 1, COPY_DST: 2, STORAGE: 4, VERTEX: 8, COPY_SRC: 16, INDEX: 32, MAP_READ: 64 };
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
globalThis.GPUTextureUsage = { RENDER_ATTACHMENT: 1 };
globalThis.GPUMapMode = { READ: 1 };

function deferred() {
    let resolve, reject;
    const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
    return { promise, resolve, reject };
}

// Recording mock only: actual WGSL and buffer contents are checked by the browser probe.
function makeGpu() {
    const buffers = [], groups = [], writes = [], submissions = [], scopes = [], scopeResults = [], fences = [];
    const lost = deferred();
    const device = {
        lost: lost.promise,
        limits: { maxTextureDimension2D: 4096 },
        createBuffer(descriptor) {
            const buffer = { descriptor, bytes: new Uint8Array(descriptor.size), destroyCalls: 0,
                mapState: 'unmapped',
                async mapAsync(mode) {
                    assert.equal(mode, GPUMapMode.READ);
                    assert.ok(descriptor.usage & GPUBufferUsage.MAP_READ);
                    assert.equal(this.mapState, 'unmapped');
                    if (this.mapError) throw this.mapError;
                    if (this.mapGate) await this.mapGate.promise;
                    this.mapState = 'mapped';
                },
                getMappedRange(offset = 0, size = descriptor.size - offset) {
                    assert.equal(this.mapState, 'mapped');
                    return this.bytes.buffer.slice(offset, offset + size);
                },
                unmap() { this.mapState = 'unmapped'; },
                destroy() { ++this.destroyCalls; this.mapState = 'unmapped'; } };
            buffers.push(buffer); return buffer;
        },
        createBindGroupLayout: descriptor => descriptor,
        createBindGroup(descriptor) { groups.push(descriptor); return descriptor; },
        createPipelineLayout: descriptor => descriptor,
        createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
        createRenderPipeline: descriptor => descriptor,
        createComputePipelineAsync: async descriptor => descriptor,
        createTexture: descriptor => ({ descriptor, createView: () => ({}), destroy() {} }),
        pushErrorScope(filter) { scopes.push(filter); },
        popErrorScope() {
            assert.ok(scopes.length, 'Unpaired GPU error scope'); scopes.pop();
            return Promise.resolve(scopeResults.shift() ?? null);
        },
        createCommandEncoder() {
            const commands = [];
            return {
                beginComputePass(descriptor) {
                    const command = ['compute', descriptor.label];
                    commands.push(command);
                    return { setPipeline() {}, setBindGroup(index, group) { command[2] = group; },
                        dispatchWorkgroups() {}, end() {} };
                },
                beginRenderPass() {
                    let vertex, bindings = [];
                    return { setPipeline() {}, setViewport() {},
                        setBindGroup(index, binding) { bindings[index] = binding; },
                        setVertexBuffer(index, buffer) { if (index === 0) vertex = buffer; },
                        setIndexBuffer() {},
                        draw(vertices, instances) { commands.push(['draw', vertex, instances, bindings.slice()]); },
                        drawIndexed(indices, instances) { commands.push(['draw', vertex, instances, bindings.slice()]); },
                        end() {} };
                },
                copyBufferToBuffer(...args) { commands.push(['copy', ...args]); },
                clearBuffer(buffer, offset = 0, size = buffer.descriptor.size - offset) {
                    commands.push(['clear', buffer, offset, size]);
                },
                finish() { return commands; },
            };
        },
        queue: {
            writeBuffer(buffer, offset, data) {
                const bytes = new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength);
                writes.push({ buffer, offset, values: Array.from(bytes) });
                buffer.bytes.set(bytes, offset);
            },
            submit(commandBuffers) {
                const commands = commandBuffers.flat();
                submissions.push(commands);
                for (const command of commands) {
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
    return { device, lost, buffers, groups, writes, submissions, scopes, scopeResults, fences };
}

function packet(sequence, prefix, additions = [], position = camera.position) {
    const updates = new Uint8Array(prefix * 6).fill(255);
    const fresh = new Uint8Array(additions.length * 6);
    const records = new DataView(fresh.buffer);
    additions.forEach((slot, index) => {
        records.setUint16(index * 6, slot, true);
        records.setUint8(index * 6 + 2, 128);
        records.setUint8(index * 6 + 3, 128);
        records.setUint16(index * 6 + 4, 32768, true);
    });
    return { update: { header: { sequence, byteLength: updates.length }, bytes: updates },
        newBoids: { header: { sequence, byteLength: fresh.length, camera: { ...camera, position } }, bytes: fresh } };
}

async function complete(r, stage, value) {
    const pending = stage.decode(value);
    r.fences.at(-1).resolve();
    await pending;
    return stage.presentation;
}

function makeRenderer(r, stage) {
    const canvas = { width: 512, height: 512, clientWidth: 512, clientHeight: 512 };
    const context = { getCurrentTexture: () => ({ createView: () => ({}) }) };
    const failures = [];
    const renderer = new NetworkRenderer(r.device, context, canvas, 'rgba8unorm', stage,
        { textContent: '' }, error => failures.push(error));
    return { renderer, failures };
}

function view(translation = 0) {
    const identity = () => new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
    const matrix = identity(); matrix[12] = translation;
    return { projectionMatrix: identity(), transform: { matrix: identity(), inverse: { matrix } } };
}

function submitXR(r, renderer, time, views = [view()]) {
    const snapshot = renderer.prepareFrame(time);
    const encoder = r.device.createCommandEncoder();
    const pass = encoder.beginRenderPass();
    const drawn = views.map((value, index) => renderer.drawXR(pass, value, index));
    pass.end(); r.device.queue.submit([encoder.finish()]);
    return { snapshot, drawn, commands: r.submissions.at(-1) };
}

test('presentation resources are separate, preallocated and copy only the validated prefix after all decode passes', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const allocated = r.buffers.length;
    const first = await complete(r, stage, packet(0, 8, [0, 0x8007]));
    assert.notEqual(first.boids.nextState, stage.boids.nextState);
    assert.notEqual(first.boids.previousState, stage.boids.previousState);
    assert.notEqual(first.boids.newBoidMap, stage.boids.newBoidMap);
    assert.equal(first.interpolationBindGroup.entries.find(entry => entry.binding === 0).resource.buffer,
        first.boids.previousState);
    assert.equal(first.interpolationBindGroup.entries.find(entry => entry.binding === 1).resource.buffer,
        first.boids.newBoidMap);
    assert.ok(stage.boids.newBoidMap.descriptor.usage & GPUBufferUsage.COPY_SRC);
    const commands = r.submissions[0];
    assert.equal(commands.filter(command => command[0] === 'compute').length, 3);
    const copies = commands.filter(command => command[0] === 'copy');
    assert.ok(copies.every(command => commands.indexOf(command) >
        commands.findLastIndex(candidate => candidate[0] === 'compute')));
    const snapshotCopies = copies.filter(command => !(command[3].descriptor.usage & GPUBufferUsage.MAP_READ));
    const statusCopies = copies.filter(command => command[3].descriptor.usage & GPUBufferUsage.MAP_READ);
    assert.equal(statusCopies.length, 1);
    assert.equal(statusCopies[0][5], 64, 'Healthy decoder validation should read only its compact status');
    assert.deepEqual(snapshotCopies.map(command => command[5]), [8 * 32, 8 * 32, 8 * 4]);
    assert.deepEqual(snapshotCopies.map(command => command[1]),
        [stage.boids.previousState, stage.boids.nextState, stage.boids.newBoidMap]);
    assert.deepEqual(snapshotCopies.map(command => command[3]),
        [first.boids.previousState, first.boids.nextState, first.boids.newBoidMap]);
    const second = await complete(r, stage, packet(1, 0));
    assert.notEqual(second.bank, first.bank);
    assert.equal(second.interpolationBindGroup.entries.find(entry => entry.binding === 0).resource.buffer,
        second.boids.previousState);
    assert.equal(second.interpolationBindGroup.entries.find(entry => entry.binding === 1).resource.buffer,
        second.boids.newBoidMap);
    assert.equal(r.submissions[1].filter(command => command[0] === 'compute').length, 3);
    const emptyCopies = r.submissions[1].filter(command => command[0] === 'copy');
    assert.equal(emptyCopies.length, 1, 'Empty publications should copy only decoder status');
    assert.equal(emptyCopies[0][5], 64);
    const third = await complete(r, stage, packet(2, 257, [256]));
    assert.equal(third.bank, first.bank);
    assert.equal(third.boids, first.boids);
    assert.equal(r.buffers.length, allocated, 'Decode allocated another GPU buffer');
    assert.deepEqual(r.submissions[2].filter(command => command[0] === 'copy' &&
        !(command[3].descriptor.usage & GPUBufferUsage.MAP_READ)).map(command => command[5]),
        [257 * 32, 257 * 32, 257 * 4]);
    assert.equal(r.fences.length, 3, 'Snapshot copies added another queue fence');
    const report = stage.presentationReport();
    assert.equal(report.completedCopies, 3, 'Empty publication must remain a completed generation');
    assert.equal(report.completedCopyBytes, (8 + 257) * 68);
    assert.equal(report.allocatedSnapshotBytes, 257 * 68 * 2);
    stage.dispose();
});

test('first publication waits for both GPU completion and scopes, with scopes closed before awaiting', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    assert.equal(stage.presentation, undefined);
    const scope = deferred(); r.scopeResults.push(scope.promise);
    const pending = stage.decode(packet(0, 8, [7]));
    assert.equal(r.scopes.length, 0, 'Decode kept scopes open across the queue wait');
    assert.equal(stage.renderable, false);
    assert.equal(stage.drawState.status, 'unpublished');
    assert.equal(stage.drawState.decodingSequence, 0);
    r.fences[0].resolve(); await new Promise(setImmediate);
    assert.equal(stage.presentation, undefined);
    scope.resolve(null); await pending;
    assert.equal(stage.renderable, true);
    assert.equal(stage.presentation.sequence, 0);
    assert.equal(stage.presentation.drawBound, 8);
    assert.equal(stage.drawState.decodingSequence, null);
    assert.equal(stage.drawState.presentationBank, stage.presentation.bank);
    stage.dispose();
});

test('a candidate generation stays unpublished until decoder status has been read', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const statusReadback = r.buffers.find(buffer => buffer.descriptor.usage & GPUBufferUsage.MAP_READ);
    assert.ok(statusReadback, 'Decoder did not allocate its status readback');
    statusReadback.mapGate = deferred();
    const pending = stage.decode(packet(0, 8, [7]));
    r.fences[0].resolve();
    await new Promise(setImmediate);
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.drawState.completedSequence, null);
    assert.equal(stage.drawState.decodingSequence, 0);
    statusReadback.mapGate.resolve();
    await pending;
    assert.equal(stage.presentation.sequence, 0);
    assert.equal(statusReadback.mapState, 'unmapped');
    stage.dispose();
});

test('a decoder status readback failure cannot publish a candidate generation', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const first = await complete(r, stage, packet(0, 8, [7]));
    const statusReadback = r.buffers.find(buffer => buffer.descriptor.usage & GPUBufferUsage.MAP_READ);
    statusReadback.mapError = new Error('controlled decoder status readback failure');
    const pending = stage.decode(packet(1, 2, [1]));
    const rejection = assert.rejects(pending, /controlled decoder status readback failure/);
    r.fences.at(-1).resolve();
    await rejection;
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.drawState.status, 'failed');
    assert.equal(stage.drawState.completedSequence, first.sequence);
    assert.equal(stage.drawCount, first.drawBound);
    assert.equal(r.scopes.length, 0);
    stage.dispose();
});

test('a shader-reported initialization failure never publishes the copied candidate', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const first = await complete(r, stage, packet(0, 8, [7]));
    const pending = stage.decode(packet(1, 2, [1]));
    const statusReadback = r.buffers.find(buffer => buffer.descriptor.label === 'network decode status readback');
    assert.ok(statusReadback);
    // Simulate the GPU's compact report: invalid ray, one rejected new record, slot 1.
    new Uint32Array(statusReadback.bytes.buffer).set([8, 0, 1, 1]);
    const rejection = assert.rejects(pending);
    r.fences.at(-1).resolve();
    await rejection;
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.drawState.status, 'failed');
    assert.equal(stage.drawState.completedSequence, first.sequence);
    assert.equal(stage.drawCount, first.drawBound);
    assert.equal(stage.presentationReport().completedCopies, 1);
    await assert.rejects(stage.decode(packet(2, 2, [1])), /fresh session/);
    stage.dispose();
});

test('a missing shader layout witness rejects a valid packet before candidate publication', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const first = await complete(r, stage, packet(0, 8, [7]));
    let accepted = false;
    const pending = stage.decode(packet(1, 2, [1])).then(() => { accepted = true; });
    const statusReadback = r.buffers.find(buffer => buffer.descriptor.label === 'network decode status readback');
    const words = new Uint32Array(statusReadback.bytes.buffer);
    assert.deepEqual(Array.from(words.subarray(0, 4)), [0, 0, 0, 0xffffffff]);
    words[15] = 0;
    const rejection = assert.rejects(pending, /layout|tag|witness/i);
    r.fences.at(-1).resolve();
    await rejection;
    assert.equal(accepted, false, 'A failed decode must not resolve the packet-acceptance callback');
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.renderable, false);
    assert.equal(stage.drawState.status, 'failed');
    assert.equal(stage.drawState.completedSequence, first.sequence);
    assert.equal(stage.presentationReport().completedCopies, 1);
    stage.dispose();
});

test('I1 uses consecutive completion intervals across alternating banks in both modes', async t => {
    for (const enabled of [false, true]) {
        const r = makeGpu();
        let now = 100;
        t.mock.method(performance, 'now', () => now);
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder', enabled);
        const first = await complete(r, stage, packet(0, 8, [0]));
        assert.equal(stage.interpolation.factor(100, first.timing), 1);
        now = 160;
        const second = await complete(r, stage, packet(1, 8, [0]));
        assert.equal(second.timing.interval, 60);
        assert.equal(stage.interpolation.factor(190, second.timing), enabled ? 0.5 : 1);
        now = 250;
        const third = await complete(r, stage, packet(2, 8, [0]));
        assert.equal(third.bank, first.bank);
        assert.equal(third.timing.interval, 90, 'Clock measured the bank reuse interval instead of packet interval');
        assert.equal(stage.interpolation.factor(295, third.timing), enabled ? 0.5 : 1);
        assert.equal(second.timing.interval, 60, 'Publishing another bank mutated an older timing descriptor');
        assert.equal(first.timing.completionTime, 100);
        stage.dispose();
        t.mock.restoreAll();
    }
});

test('pending decode keeps a nonempty completed generation drawable for multiple frames and current XR views', async () => {
    for (const enabled of [false, true]) {
        const r = makeGpu();
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder', enabled);
        const { renderer } = makeRenderer(r, stage);
        assert.deepEqual(submitXR(r, renderer, 0).drawn, [false]);
        const first = await complete(r, stage, packet(0, 8, [7]));
        const pending = stage.decode(packet(1, 2, [1], [3, 4, 5]));
        assert.equal(stage.presentation, first);
        assert.equal(stage.camera, first.camera);
        assert.equal(stage.renderable, true);
        assert.equal(stage.drawState.status, 'ready');
        assert.equal(stage.drawState.decodingSequence, 1);
        for (const time of [1000, 1016, 1032]) {
            const frame = submitXR(r, renderer, time, [view(), view(2)]);
            assert.deepEqual(frame.drawn, [true, true]);
            assert.equal(frame.snapshot.completedSequence, 0);
            for (const command of frame.commands) {
                assert.equal(command[1], first.boids.nextState);
                assert.equal(command[2], 8);
                assert.equal(command[3][1], first.interpolationBindGroup);
            }
            assert.notEqual(frame.commands[0][3][0], frame.commands[1][3][0]);
        }
        r.fences.at(-1).resolve(); await pending;
        assert.notEqual(stage.presentation, first);
        assert.notEqual(stage.camera, first.camera);
        const frame = submitXR(r, renderer, 1050);
        assert.equal(frame.commands[0][1], stage.presentation.boids.nextState);
        assert.equal(frame.commands[0][2], 2);
        renderer.dispose();
    }
});

test('frame preparation acquires one presentation for all views without reading a later publication', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const first = await complete(r, stage, packet(0, 8, [7]));
    const second = await complete(r, stage, packet(1, 2, [1]));
    let active = first, reads = 0, updates = 0;
    const originalUpdate = stage.interpolation.update.bind(stage.interpolation);
    stage.interpolation.update = (...args) => { ++updates; return originalUpdate(...args); };
    const surface = { camera: first.camera, interpolation: stage.interpolation, renderable: true,
        get presentation() { ++reads; return active; },
        get drawState() { return { status: 'ready', drawBound: active.drawBound, slotCapacity: 257,
            completedSequence: active.sequence, decodingSequence: null, presentationBank: active.bank }; },
        dispose() { stage.dispose(); } };
    const { renderer } = makeRenderer(r, surface);
    const snapshot = renderer.prepareFrame(1000);
    active = second;
    const encoder = r.device.createCommandEncoder(); const pass = encoder.beginRenderPass();
    assert.equal(renderer.drawXR(pass, view(), 0), true);
    assert.equal(renderer.drawXR(pass, view(2), 1), true);
    pass.end(); r.device.queue.submit([encoder.finish()]);
    assert.equal(reads, 1);
    assert.equal(updates, 1);
    assert.equal(snapshot.completedSequence, 0);
    for (const command of r.submissions.at(-1)) {
        assert.equal(command[1], first.boids.nextState);
        assert.equal(command[2], 8);
        assert.equal(command[3][1], first.interpolationBindGroup);
    }
    renderer.dispose();
});

test('queued draws using a retired bank precede the next overwrite on the same queue', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const { renderer } = makeRenderer(r, stage);
    const first = await complete(r, stage, packet(0, 8, [7]));
    submitXR(r, renderer, 1000);
    const oldDrawIndex = r.submissions.length - 1;
    await complete(r, stage, packet(1, 2, [1]));
    submitXR(r, renderer, 1100);
    const pending = stage.decode(packet(2, 257, [256]));
    const overwriteIndex = r.submissions.length - 1;
    assert.ok(oldDrawIndex < overwriteIndex);
    assert.equal(r.submissions[oldDrawIndex][0][1], first.boids.nextState);
    assert.ok(r.submissions[overwriteIndex].some(command => command[0] === 'copy' && command[3] === first.boids.nextState));
    const during = submitXR(r, renderer, 1200);
    assert.notEqual(during.commands[0][1], first.boids.nextState);
    r.fences.at(-1).resolve(); await pending;
    assert.equal(stage.presentation.bank, first.bank);
    renderer.dispose();
});

test('empty publication remains empty during later decode and shrink/grow never changes allocation capacity', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const { renderer } = makeRenderer(r, stage);
    await complete(r, stage, packet(0, 8, [7]));
    const removal = stage.decode(packet(1, 0));
    assert.deepEqual(submitXR(r, renderer, 1000).drawn, [true]);
    r.fences.at(-1).resolve(); await removal;
    assert.equal(stage.drawCount, 0);
    assert.equal(stage.drawState.status, 'empty');
    const growth = stage.decode(packet(2, 257, [256]));
    const empty = submitXR(r, renderer, 1100);
    assert.deepEqual(empty.drawn, [false]);
    assert.equal(empty.snapshot.status, 'empty');
    assert.equal(empty.snapshot.completedSequence, 1);
    assert.equal(empty.snapshot.decodingSequence, 2);
    assert.deepEqual(empty.commands, []);
    r.fences.at(-1).resolve(); await growth;
    assert.equal(stage.slotCapacity, 257);
    assert.equal(stage.drawCount, 257);
    assert.deepEqual(submitXR(r, renderer, 1200).drawn, [true]);
    renderer.dispose();
});

test('queue, error-scope and interpolation failures never publish a candidate generation', async () => {
    for (const kind of ['queue', 'scope', 'clock']) {
        const r = makeGpu();
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
        const first = await complete(r, stage, packet(0, 8, [7]));
        if (kind === 'scope') r.scopeResults.push({ message: 'controlled failure' });
        if (kind === 'clock') stage.interpolation.complete = () => { throw new Error('controlled failure'); };
        const pending = stage.decode(packet(1, 2, [1]));
        const rejected = assert.rejects(pending, /controlled failure/);
        if (kind === 'queue') r.fences.at(-1).reject(new Error('controlled failure'));
        else r.fences.at(-1).resolve();
        await rejected;
        assert.equal(stage.presentation, undefined);
        assert.equal(stage.renderable, false);
        assert.equal(stage.drawState.status, 'failed');
        assert.equal(stage.drawState.completedSequence, first.sequence);
        assert.equal(stage.drawCount, first.drawBound);
        assert.equal(r.scopes.length, 0);
        await assert.rejects(stage.decode(packet(2, 8, [7])));
        stage.dispose();
    }
});

test('invalid destinations cannot update either camera or enqueue snapshot copies', async () => {
    for (const mode of [0, 0x8000]) {
        const r = makeGpu();
        const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
        const first = await complete(r, stage, packet(0, 8, [7]));
        const writes = r.writes.length, submissions = r.submissions.length;
        const invalid = packet(1, 1, [mode | 7]);
        invalid.newBoids.header.camera.inverseProjView = new Float32Array(16);
        await assert.rejects(stage.decode(invalid), /outside the update slot prefix/);
        assert.equal(r.writes.length, writes);
        assert.equal(r.submissions.length, submissions);
        assert.equal(stage.drawState.completedSequence, first.sequence);
        stage.dispose();
    }
});

test('concurrent direct decode is rejected without creating another submission or losing the first result', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const pending = stage.decode(packet(0, 8, [7]));
    await assert.rejects(stage.decode(packet(1, 2, [1])));
    assert.equal(r.submissions.length, 1);
    assert.equal(r.fences.length, 1);
    r.fences[0].resolve(); await pending;
    assert.equal(stage.presentation.sequence, 0);
    stage.dispose();
});

test('dispose while decoding invalidates publication immediately and destroys resources only once', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    await complete(r, stage, packet(0, 8, [7]));
    const pending = stage.decode(packet(1, 2, [1]));
    const rejected = assert.rejects(pending);
    let completions = 0;
    stage.interpolation.complete = () => { ++completions; };
    stage.dispose(); stage.dispose();
    assert.equal(stage.renderable, false);
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.drawState.status, 'disposed');
    await assert.rejects(stage.decode(packet(2, 8, [7])));
    r.fences.at(-1).resolve(); await rejected;
    assert.equal(completions, 0);
    assert.equal(stage.drawState.completedSequence, 0);
    assert.ok(r.buffers.every(buffer => buffer.destroyCalls === 1));
    assert.equal(r.scopes.length, 0);
});

test('device loss prevents publication even if the pending queue fence subsequently resolves', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    await complete(r, stage, packet(0, 8, [7]));
    const pending = stage.decode(packet(1, 2, [1]));
    const rejected = assert.rejects(pending);
    r.lost.resolve({ reason: 'unknown', message: 'controlled device loss' });
    await new Promise(setImmediate);
    assert.equal(stage.presentation, undefined);
    assert.equal(stage.renderable, false);
    r.fences.at(-1).resolve(); await rejected;
    assert.equal(stage.drawState.completedSequence, 0);
    stage.dispose();
    assert.ok(r.buffers.every(buffer => buffer.destroyCalls === 1));
});

test('presentation copy bounds reject invalid callers and destruction is idempotent', () => {
    const r = makeGpu();
    const bank = new NetworkPresentation(r.device, 257, 0);
    const source = { previousState: {}, nextState: {}, newBoidMap: {} };
    for (const count of [-1, 0.5, 258, NaN]) {
        const encoder = r.device.createCommandEncoder();
        assert.throws(() => bank.copyFrom(encoder, source, count), RangeError);
        assert.deepEqual(encoder.finish(), []);
    }
    bank.destroy(); bank.destroy();
    assert.ok(r.buffers.every(buffer => buffer.destroyCalls === 1));
    assert.throws(() => bank.copyFrom(r.device.createCommandEncoder(), source, 1));
});

test('O3 draw metrics continue counting real old-generation draws while decoding', async () => {
    const r = makeGpu();
    const stage = await NetworkStage.create(r.device, 257, 'mock decoder');
    const d = new NetworkDrawDiagnostics();
    d.observe(stage.drawState, 0, 1);
    await complete(r, stage, packet(0, 8, [7]));
    const pending = stage.decode(packet(1, 0));
    d.observe(stage.drawState, 2, 2);
    d.observe(stage.drawState, 1, 1);
    r.fences.at(-1).resolve(); await pending;
    d.observe(stage.drawState, 0, 1);
    const report = d.report();
    assert.equal(report.requestedInstances, 24);
    assert.equal(report.clearOnlyByReason.decoding, 0);
    assert.equal(report.clearOnlyByReason.empty, 1);
    assert.equal(report.clearOnlyByReason.unpublished, 1);
    assert.equal(report.presentation.variant, 'o2-banked-presentation-v1');
    assert.equal(report.presentation.observedSubmissions, 4);
    assert.equal(report.presentation.submissionsDuringDecode, 2);
    assert.equal(report.presentation.boidSubmissionsDuringDecode, 2);
    assert.equal(report.presentation.lastBank, 1);
    stage.dispose();
});

test('partial GPU initialization releases every buffer already owned by the failed construction', async () => {
    for (const owner of ['decoder', 'camera', 'interpolation', 'bank', 'stage-camera', 'stage-scope']) {
        const r = makeGpu();
        let groups = 0, allocations = 0;
        const createGroup = r.device.createBindGroup;
        const createBuffer = r.device.createBuffer;
        r.device.createBindGroup = descriptor => {
            ++groups;
            if ((['decoder', 'camera', 'interpolation'].includes(owner) && groups === 1) ||
                (owner === 'stage-camera' && groups === 3)) throw new Error('controlled construction failure');
            return createGroup(descriptor);
        };
        r.device.createBuffer = descriptor => {
            if (owner === 'bank' && ++allocations === 3) throw new Error('controlled construction failure');
            return createBuffer(descriptor);
        };
        if (owner === 'stage-scope') r.scopeResults.push(null, null, null, { message: 'controlled construction failure' });
        const construct = () => {
            if (owner === 'decoder') return new NetworkBoidState(r.device, 257);
            if (owner === 'camera') return new NetworkCamera(r.device);
            if (owner === 'interpolation') return new NetworkInterpolation(r.device,
                { previousState: {}, nextState: {}, newBoidMap: {} });
            if (owner === 'bank') return new NetworkPresentation(r.device, 257, 0);
            return NetworkStage.create(r.device, 257, 'mock decoder');
        };
        await assert.rejects(async () => construct(), /controlled construction failure/, owner);
        assert.ok(r.buffers.length > 0, `${owner}: fixture never allocated a resource`);
        assert.ok(r.buffers.every(buffer => buffer.destroyCalls === 1), `${owner}: a buffer leaked or was destroyed twice`);
        assert.equal(r.scopes.length, 0, `${owner}: an initialization scope remained open`);
    }
});
