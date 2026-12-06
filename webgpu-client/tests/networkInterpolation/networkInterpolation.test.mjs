import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkInterpolation } = require(resolve('.xr-test/client/stage/networkInterpolation.js'));
const { NetworkStage } = require(resolve('.xr-test/client/stage/networkStage.js'));
const { receiveNetworkMessage } = require(resolve('.xr-test/client/network/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.xr-test/client/network/cudaPacket.js'));
const fixtures = JSON.parse(readFileSync(new URL('../networkCamera/cameraFixtures.json', import.meta.url), 'utf8'));

globalThis.GPUBufferUsage = { UNIFORM: 1, COPY_DST: 2, STORAGE: 4, VERTEX: 8, COPY_SRC: 16 };
globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };

function makeInterpolation(enabled = true) {
    const buffers = [];
    const layouts = [];
    const groups = [];
    const writes = [];
    const submissions = [];
    const boids = { previousState: {}, nextState: {}, newBoidMap: {} };
    const device = {
        createBuffer(descriptor) {
            const buffer = { descriptor, destroyCalls: 0, destroy() { ++this.destroyCalls; } };
            buffers.push(buffer);
            return buffer;
        },
        createBindGroupLayout(descriptor) {
            const layout = { descriptor };
            layouts.push(layout);
            return layout;
        },
        createBindGroup(descriptor) {
            const group = { descriptor };
            groups.push(group);
            return group;
        },
        queue: {
            writeBuffer(buffer, offset, data) {
                writes.push({ buffer, offset, data, values: Array.from(data) });
            },
            submit(commands) { submissions.push(commands); },
        },
    };
    const interpolation = new NetworkInterpolation(device, boids, enabled);
    return { interpolation, boids, buffers, layouts, groups, writes, submissions };
}

test('interpolation binds existing history and slot identity read-only in the vertex stage', () => {
    const r = makeInterpolation();
    assert.equal(r.buffers.length, 1);
    assert.equal(r.buffers[0].descriptor.size, 16);
    assert.equal(r.buffers[0].descriptor.usage, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    assert.equal(r.layouts.length, 1);
    assert.equal(r.groups.length, 1);
    assert.equal(r.interpolation.layout, r.layouts[0]);
    assert.equal(r.interpolation.bindGroup, r.groups[0]);
    const entries = r.layouts[0].descriptor.entries;
    assert.equal(entries.length, 3);
    for (const entry of entries) assert.equal(entry.visibility, GPUShaderStage.VERTEX);
    assert.equal(entries.find(entry => entry.binding === 0).buffer.type, 'read-only-storage');
    assert.equal(entries.find(entry => entry.binding === 1).buffer.type, 'read-only-storage');
    assert.equal(entries.find(entry => entry.binding === 2).buffer.type, 'uniform');
    const bindings = r.groups[0].descriptor;
    assert.equal(bindings.layout, r.interpolation.layout);
    assert.equal(bindings.entries.length, 3);
    assert.equal(bindings.entries.find(entry => entry.binding === 0).resource.buffer, r.boids.previousState);
    assert.equal(bindings.entries.find(entry => entry.binding === 1).resource.buffer, r.boids.newBoidMap);
    assert.equal(bindings.entries.find(entry => entry.binding === 2).resource.buffer, r.buffers[0]);
});

test('first successful packet renders current state until a second completion establishes an interval', () => {
    const { interpolation } = makeInterpolation();
    assert.equal(interpolation.factor(0), 1);
    interpolation.complete(100);
    assert.equal(interpolation.factor(99), 1);
    assert.equal(interpolation.factor(100), 1);
    assert.equal(interpolation.factor(1000), 1);
    interpolation.complete(162.5);
    assert.equal(interpolation.factor(162.5), 0);
    assert.equal(interpolation.factor(193.75), 0.5);
    assert.equal(interpolation.factor(225), 1);
});

test('each pair uses its observed completion interval rather than a fixed update frequency', () => {
    const { interpolation } = makeInterpolation();
    interpolation.complete(0);
    interpolation.complete(80);
    assert.equal(interpolation.factor(100), 0.25);
    assert.equal(interpolation.factor(120), 0.5);
    interpolation.complete(200);
    assert.equal(interpolation.factor(230), 0.25);
    assert.equal(interpolation.factor(260), 0.5);
    assert.equal(interpolation.factor(320), 1);
});

test('early replacement starts the new authoritative pair and does not retain an invented display history', () => {
    const { interpolation } = makeInterpolation();
    interpolation.complete(0);
    interpolation.complete(100);
    assert.equal(interpolation.factor(125), 0.25);
    interpolation.complete(125);
    assert.equal(interpolation.factor(125), 0);
    assert.equal(interpolation.factor(137.5), 0.5);
    assert.equal(interpolation.factor(150), 1);
});

test('late packets hold the current endpoint without extrapolation and use the new observed interval', () => {
    const { interpolation } = makeInterpolation();
    interpolation.complete(0);
    interpolation.complete(100);
    assert.equal(interpolation.factor(200), 1);
    assert.equal(interpolation.factor(10000), 1);
    interpolation.complete(500);
    assert.equal(interpolation.factor(500), 0);
    assert.equal(interpolation.factor(700), 0.5);
    assert.equal(interpolation.factor(900), 1);
});

test('a burst of completed packets retains only the last adjacent pair without uploading between frames', () => {
    const r = makeInterpolation();
    for (const time of [0, 100, 110, 112]) r.interpolation.complete(time);
    assert.equal(r.writes.length, 0);
    assert.equal(r.interpolation.factor(112), 0);
    assert.equal(r.interpolation.factor(113), 0.5);
    assert.equal(r.interpolation.factor(114), 1);
    r.interpolation.update(113);
    assert.equal(r.writes.length, 1);
    assert.deepEqual(r.writes[0].values, [0.5, 0, 0, 0]);
});

test('zero and negative elapsed times clamp safely without changing the pair', () => {
    const { interpolation } = makeInterpolation();
    interpolation.complete(10);
    interpolation.complete(60);
    assert.equal(interpolation.factor(-100), 0);
    assert.equal(interpolation.factor(59.9), 0);
    assert.equal(interpolation.factor(60), 0);
    assert.equal(interpolation.factor(85), 0.5);
    assert.equal(interpolation.factor(110), 1);
    assert.equal(interpolation.factor(111), 1);
});

test('equal or backward completion times fall back to current state and recover on a positive interval', () => {
    const { interpolation } = makeInterpolation();
    interpolation.complete(100);
    interpolation.complete(100);
    assert.equal(interpolation.factor(100), 1);
    assert.equal(interpolation.factor(150), 1);
    interpolation.complete(80);
    assert.equal(interpolation.factor(80), 1);
    assert.equal(interpolation.factor(100), 1);
    interpolation.complete(120);
    assert.equal(interpolation.factor(120), 0);
    assert.equal(interpolation.factor(140), 0.5);
});

test('disabled interpolation retains the current-state baseline for every completion', () => {
    const { interpolation } = makeInterpolation(false);
    assert.equal(interpolation.factor(-1), 1);
    interpolation.complete(0);
    interpolation.complete(62.5);
    for (const time of [0, 62.5, 93.75, 125, 1000]) assert.equal(interpolation.factor(time), 1);
});

test('nonfinite clocks are rejected without replacing the last valid timing state', () => {
    for (const enabled of [true, false]) {
        const { interpolation } = makeInterpolation(enabled);
        interpolation.complete(0);
        interpolation.complete(100);
        for (const time of [NaN, Infinity, -Infinity]) {
            assert.throws(() => interpolation.complete(time), RangeError);
            assert.throws(() => interpolation.factor(time), RangeError);
            assert.equal(interpolation.factor(150), enabled ? 0.5 : 1);
        }
    }
});

test('frame updates reuse one uniform payload and never write or submit authoritative boid state', () => {
    const r = makeInterpolation();
    r.interpolation.complete(0);
    r.interpolation.complete(80);
    assert.equal(r.writes.length, 0);
    r.interpolation.update(100);
    assert.equal(r.writes.length, 1);
    const first = r.writes[0];
    assert.equal(first.buffer, r.buffers[0]);
    assert.equal(first.offset, 0);
    assert.ok(first.data instanceof Float32Array);
    assert.equal(first.data.length, 4);
    assert.deepEqual(first.values, [0.25, 0, 0, 0]);
    r.interpolation.update(120);
    assert.equal(r.writes.length, 2);
    assert.equal(r.writes[1].data, first.data);
    assert.deepEqual(r.writes[1].values, [0.5, 0, 0, 0]);
    for (const write of r.writes) {
        assert.notEqual(write.buffer, r.boids.previousState);
        assert.notEqual(write.buffer, r.boids.nextState);
        assert.notEqual(write.buffer, r.boids.newBoidMap);
    }
    assert.deepEqual(r.submissions, []);
    const disabled = makeInterpolation(false);
    disabled.interpolation.update(0);
    assert.deepEqual(disabled.writes.at(-1).values, [1, 0, 0, 0]);
});

test('teardown destroys only the interpolation uniform, clears timing and rejects late publication or writes', () => {
    const r = makeInterpolation();
    r.interpolation.complete(0);
    r.interpolation.complete(80);
    r.interpolation.update(120);
    assert.equal(r.interpolation.factor(120), 0.5);
    r.interpolation.destroy();
    r.interpolation.destroy();
    assert.equal(r.buffers[0].destroyCalls, 1);
    assert.equal(r.interpolation.factor(120), 1);
    assert.throws(() => r.interpolation.complete(160), /destroyed/);
    assert.throws(() => r.interpolation.update(160), /destroyed/);
    assert.equal(r.writes.length, 1);
    assert.deepEqual(r.submissions, []);
});

function deferred() {
    let resolve, reject;
    const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
    return { promise, resolve, reject };
}

function makeStageGpu() {
    const buffers = [];
    const scopes = [];
    const scopeResults = [];
    const fences = [];
    const events = [];
    const device = {
        lost: new Promise(() => {}),
        createBuffer(descriptor) {
            const buffer = { descriptor, destroyCalls: 0, destroy() { ++this.destroyCalls; } };
            buffers.push(buffer);
            return buffer;
        },
        createBindGroupLayout(descriptor) { return descriptor; },
        createBindGroup(descriptor) { return descriptor; },
        createPipelineLayout(descriptor) { return descriptor; },
        createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
        async createComputePipelineAsync(descriptor) { return descriptor; },
        pushErrorScope(filter) { scopes.push(filter); },
        async popErrorScope() {
            assert.ok(scopes.length);
            scopes.pop();
            return scopeResults.shift() ?? null;
        },
        createCommandEncoder() {
            return {
                beginComputePass() { return { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }; },
                copyBufferToBuffer() {},
                finish() { return {}; },
            };
        },
        queue: {
            writeBuffer(buffer) { events.push(buffer.descriptor.label); },
            submit() { events.push('submit'); },
            onSubmittedWorkDone() {
                const fence = deferred();
                fences.push(fence);
                return fence.promise;
            },
        },
    };
    return { device, buffers, scopes, scopeResults, fences, events };
}

function packet(sequence) {
    let result;
    setNetworkPacketCallback(value => { result = value; });
    receiveNetworkMessage(Uint8Array.from(Buffer.from(fixtures[0].wire, 'hex')).buffer, 257);
    assert.ok(result);
    result.update.header.sequence = sequence;
    result.newBoids.header.sequence = sequence;
    return result;
}

test('stage publishes timing only after successful GPU completion and error-scope resolution', async t => {
    const r = makeStageGpu();
    let now = 10;
    t.mock.method(performance, 'now', () => now);
    const stage = await NetworkStage.create(r.device, 257, 'synthetic decoder source');
    assert.equal(stage.interpolation.enabled, true);
    assert.equal(stage.renderable, false);
    assert.equal(stage.interpolation.factor(1000), 1);

    const scopesFinished = deferred();
    r.scopeResults.push(scopesFinished.promise);
    const first = stage.decode(packet(0));
    assert.equal(stage.renderable, false);
    assert.equal(r.fences.length, 1);
    now = 100;
    r.fences[0].resolve();
    await new Promise(setImmediate);
    assert.equal(stage.renderable, false);
    now = 120;
    scopesFinished.resolve(null);
    await first;
    assert.equal(stage.renderable, true);
    assert.equal(stage.interpolation.factor(1000), 1);

    now = 130;
    const second = stage.decode(packet(1));
    assert.equal(stage.renderable, true);
    assert.equal(stage.interpolation.factor(1000), 1);
    now = 200;
    r.fences[1].resolve();
    await second;
    assert.equal(stage.renderable, true);
    assert.equal(stage.interpolation.factor(200), 0);
    assert.equal(stage.interpolation.factor(240), 0.5);
    assert.equal(stage.interpolation.factor(280), 1);
    assert.equal(r.scopes.length, 0);
    assert.equal(r.events.filter(event => event === 'submit').length, 2);
    assert.equal(r.events.filter(event => event === 'network interpolation uniforms').length, 0);
});

test('failed GPU decode never publishes a new interpolation pair or restores renderability', async t => {
    for (const failure of ['queue', 'validation']) {
        const r = makeStageGpu();
        let now = 0;
        const clock = t.mock.method(performance, 'now', () => now);
        const stage = await NetworkStage.create(r.device, 257, 'synthetic decoder source');
        const first = stage.decode(packet(0));
        now = 100;
        r.fences[0].resolve();
        await first;
        const second = stage.decode(packet(1));
        now = 200;
        r.fences[1].resolve();
        await second;
        assert.equal(stage.interpolation.factor(250), 0.5);

        if (failure === 'validation') r.scopeResults.push({ message: 'deliberate failure' });
        const third = stage.decode(packet(2));
        assert.equal(stage.renderable, true);
        const rejected = assert.rejects(third, /deliberate failure/);
        now = 220;
        if (failure === 'queue') r.fences[2].reject(new Error('deliberate failure'));
        else {
            r.fences[2].resolve();
        }
        await rejected;
        assert.equal(stage.renderable, false);
        assert.equal(stage.interpolation.factor(250), 0.5);
        assert.equal(r.scopes.length, 0);
        clock.mock.restore();
    }
});

test('disabled stage still decodes every packet and keeps current-state rendering', async t => {
    const r = makeStageGpu();
    let now = 0;
    t.mock.method(performance, 'now', () => now);
    const stage = await NetworkStage.create(r.device, 257, 'synthetic decoder source', false);
    assert.equal(stage.interpolation.enabled, false);
    for (let sequence = 0; sequence < 3; ++sequence) {
        const pending = stage.decode(packet(sequence));
        now += 100;
        r.fences[sequence].resolve();
        await pending;
        assert.equal(stage.renderable, true);
        assert.equal(stage.interpolation.factor(now), 1);
        assert.equal(stage.interpolation.factor(now + 50), 1);
    }
    assert.equal(r.events.filter(event => event === 'submit').length, 3);
});

test('a stage completing after teardown cannot publish new renderable state', async () => {
    const r = makeStageGpu();
    const stage = await NetworkStage.create(r.device, 257, 'synthetic decoder source');
    const pending = stage.decode(packet(0));
    stage.dispose();
    const rejected = assert.rejects(pending, /cancelled/);
    r.fences[0].resolve();
    await rejected;
    assert.equal(stage.renderable, false);
    assert.equal(stage.interpolation.factor(1000), 1);
    const buffer = r.buffers.find(value => value.descriptor.label === 'network interpolation uniforms');
    assert.equal(buffer.destroyCalls, 1);
});
