import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkBoidState } = require(resolve('.decoder-test/client/renderers/networkBoidState.js'));
const { createPacketAcknowledgment } = require(resolve('.decoder-test/client/network/sessionWire.js'));

globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16 };
globalThis.GPUShaderStage = { COMPUTE: 1 };

function makeState() {
    const writes = [];
    const dispatches = [];
    let submissions = 0;
    const device = {
        createBuffer: descriptor => descriptor,
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        queue: {
            writeBuffer: (...args) => writes.push(args),
            submit: () => { ++submissions; },
        },
        createCommandEncoder: () => ({
            beginComputePass: () => ({
                setPipeline() {}, setBindGroup() {}, end() {},
                dispatchWorkgroups: count => dispatches.push(count),
            }),
            finish: () => ({}),
        }),
    };
    const state = new NetworkBoidState(device, 257);
    state.setComputePipelines({ copyNextToPrevious: {}, applyUpdates: {}, applyNewBoids: {} });
    return { state, device, writes, dispatches, submissions: () => submissions };
}

function packet(sequence, updateCount = 0, newCount = 0) {
    const camera = { position: [0, 0, 0], inverseProjView: new Float32Array(16), maxDepth: 10 };
    return {
        update: { header: { sequence, byteLength: updateCount * 6 }, bytes: new Uint8Array(updateCount * 6) },
        newBoids: { header: { sequence, byteLength: newCount * 6, camera }, bytes: new Uint8Array(newCount * 6) },
    };
}

test('accepted sequences start at zero and dispatch in order, including empty updates', () => {
    const { state, writes, dispatches, submissions } = makeState();
    state.compute(packet(0, 257, 1));
    state.compute(packet(1));
    assert.equal(submissions(), 2);
    assert.equal(writes.length, 6);
    assert.deepEqual(dispatches, [2, 2, 1, 2, 0, 0]);
});

test('a gap does not issue GPU writes and permanently invalidates the decoder', () => {
    const { state, writes, submissions } = makeState();
    state.compute(packet(0));
    assert.throws(() => state.compute(packet(2)), /Expected network packet 1/);
    assert.throws(() => state.compute(packet(1)), /fresh session/);
    assert.equal(writes.length, 3);
    assert.equal(submissions(), 1);
});

test('nonzero first, duplicate, reversed and mismatched header sequences are rejected', () => {
    const first = makeState();
    assert.throws(() => first.state.compute(packet(1)), /Expected network packet 0/);
    assert.equal(first.writes.length, 0);
    const duplicate = makeState();
    duplicate.state.compute(packet(0));
    assert.throws(() => duplicate.state.compute(packet(0)), /Expected network packet 1/);
    const reversed = makeState();
    reversed.state.compute(packet(0));
    reversed.state.compute(packet(1));
    assert.throws(() => reversed.state.compute(packet(0)), /Expected network packet 2/);
    const mismatch = makeState();
    const bad = packet(0);
    bad.newBoids.header.sequence = 1;
    assert.throws(() => mismatch.state.compute(bad), /Expected network packet 0/);
    assert.equal(mismatch.submissions(), 0);
});

test('invalid record counts and inconsistent lengths are rejected before GPU writes', () => {
    const malformed = [packet(0, 258), packet(0, 1, 2), packet(0, 1)];
    malformed[2].update.bytes = new Uint8Array(5);
    for (const bad of malformed) {
        const { state, writes, submissions } = makeState();
        assert.throws(() => state.compute(bad), /Invalid network packet record counts/);
        assert.equal(writes.length, 0);
        assert.equal(submissions(), 0);
    }
});

test('workgroup size and acknowledgment wire format are validated', () => {
    assert.throws(() => new NetworkBoidState(makeState().device, 257, 128), /workgroup size/);
    assert.deepEqual([...createPacketAcknowledgment(0x01020304)], [68, 79, 1, 4, 4, 3, 2, 1]);
    for (const value of [-1, 1.5, NaN, 0x100000000]) assert.throws(() => createPacketAcknowledgment(value));
});
