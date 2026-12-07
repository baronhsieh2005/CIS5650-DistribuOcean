import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { NetworkBoidState } = require(resolve('.decoder-test/client/renderers/networkBoidState.js'));
const { createPacketAcknowledgment } = require(resolve('.decoder-test/client/network/sessionWire.js'));

globalThis.GPUBufferUsage = { STORAGE: 1, VERTEX: 2, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 16, MAP_READ: 32 };
globalThis.GPUShaderStage = { COMPUTE: 1 };
globalThis.GPUMapMode = { READ: 1 };

const STATUS_LAYOUT_TAG = 0x494e4932;
function decodeStatus(words = [0, 0, 0, 0xffffffff]) {
    const status = new Uint32Array(16);
    status[15] = STATUS_LAYOUT_TAG;
    status.set(words);
    return status;
}

function makeState(status = decodeStatus(), capacity = 257, options = {}) {
    status = decodeStatus(status);
    const writes = [];
    const dispatches = [];
    const copies = [];
    const buffers = [];
    const scopes = [];
    let submissions = 0;
    const device = {
        createBuffer: descriptor => {
            const buffer = { ...descriptor, bytes: new Uint8Array(descriptor.size), destroyed: false,
                destroy() { buffer.destroyed = true; },
                mapAsync: async () => {
                    if (descriptor.label === 'network rejected input readback' && options.inputReadbackError)
                        throw new Error(options.inputReadbackError);
                }, getMappedRange: () => buffer.bytes.buffer, unmap() {} };
            buffers.push(buffer);
            return buffer;
        },
        pushErrorScope: filter => scopes.push(filter),
        popErrorScope: async () => { assert.ok(scopes.length, 'Unbalanced GPU audit error scope'); scopes.pop(); return null; },
        createBindGroupLayout: () => ({}),
        createPipelineLayout: () => ({}),
        createBindGroup: () => ({}),
        queue: {
            writeBuffer: (buffer, offset, data) => {
                const bytes = data instanceof ArrayBuffer ? new Uint8Array(data)
                    : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
                buffer.bytes.set(bytes, offset);
                writes.push([buffer, offset, bytes.slice()]);
            },
            submit: commands => { ++submissions; for (const command of commands) command(); },
        },
        createCommandEncoder: () => {
            const operations = [];
            return {
                clearBuffer: (buffer, offset = 0, size = buffer.size - offset) =>
                    operations.push(() => buffer.bytes.fill(0, offset, offset + size)),
                copyBufferToBuffer: (source, sourceOffset, target, targetOffset, size) => {
                    copies.push({ source, sourceOffset, target, targetOffset, size });
                    operations.push(() => {
                        // This suite checks controller behavior; it explicitly injects GPU results.
                        // Actual shader behavior is exercised by decoder.test.mjs on WebGPU.
                        const bytes = source.label === 'network decode status' ? new Uint8Array(status.buffer) : source.bytes;
                        target.bytes.set(bytes.subarray(sourceOffset, sourceOffset + size), targetOffset);
                    });
                },
                beginComputePass: () => ({
                    setPipeline() {}, setBindGroup() {}, end() {},
                    dispatchWorkgroups: count => dispatches.push(count),
                }),
                finish: () => () => { for (const operation of operations) operation(); },
            };
        },
    };
    const state = new NetworkBoidState(device, capacity);
    state.setComputePipelines({ copyNextToPrevious: {}, applyUpdates: {}, applyNewBoids: {} });
    return { state, device, writes, dispatches, copies, buffers, scopes, status, submissions: () => submissions };
}

function rejectedNewStatus(value, { record = 1, slot = 20011, gpuBytes = value.newBoids.bytes } = {}) {
    const padded = new Uint8Array((gpuBytes.length + 3) & ~3);
    padded.set(gpuBytes);
    const word = Math.floor(record * 6 / 4);
    const words = new Uint32Array(padded.buffer);
    return decodeStatus([32, 0, 1, slot, record, slot,
        value.update.bytes.length / 6, 257, value.newBoids.bytes.length / 6,
        value.update.header.sequence, slot, 32, word, words[word], words[word + 1], STATUS_LAYOUT_TAG]);
}

function packet(sequence, updateCount = 0, newCount = 0) {
    const camera = { position: [0, 0, 0], inverseProjView: new Float32Array([
        1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]), maxDepth: 10 };
    const fresh = new Uint8Array(newCount * 6), records = new DataView(fresh.buffer);
    for (let record = 0; record < newCount; ++record) {
        records.setUint16(record * 6, record | 0x8000, true);
        records.setUint8(record * 6 + 3, 255);
        records.setUint16(record * 6 + 4, 32768, true);
    }
    return {
        update: { header: { sequence, byteLength: updateCount * 6 }, bytes: new Uint8Array(updateCount * 6).fill(255) },
        newBoids: { header: { sequence, byteLength: newCount * 6, camera }, bytes: fresh },
    };
}

test('accepted sequences start at zero and dispatch in order, including empty updates', async () => {
    const { state, writes, dispatches, submissions } = makeState();
    state.compute(packet(0, 257, 1));
    await state.validateDecode();
    state.compute(packet(1));
    await state.validateDecode();
    assert.equal(submissions(), 2);
    assert.ok(writes.length >= 6);
    assert.deepEqual(dispatches, [2, 2, 1, 2, 0, 0]);
});

test('a gap does not issue GPU writes and permanently invalidates the decoder', async () => {
    const { state, writes, submissions } = makeState();
    state.compute(packet(0));
    await state.validateDecode();
    const acceptedWrites = writes.length;
    assert.throws(() => state.compute(packet(2)), /Expected network packet 1/);
    assert.throws(() => state.compute(packet(1)), /fresh session/);
    assert.equal(writes.length, acceptedWrites);
    assert.equal(submissions(), 1);
});

test('nonzero first, duplicate, reversed and mismatched header sequences are rejected', async () => {
    const first = makeState();
    assert.throws(() => first.state.compute(packet(1)), /Expected network packet 0/);
    assert.equal(first.writes.length, 0);
    const duplicate = makeState();
    duplicate.state.compute(packet(0));
    await duplicate.state.validateDecode();
    assert.throws(() => duplicate.state.compute(packet(0)), /Expected network packet 1/);
    const reversed = makeState();
    reversed.state.compute(packet(0));
    await reversed.state.validateDecode();
    reversed.state.compute(packet(1));
    await reversed.state.validateDecode();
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

test('wire-backed invalid slot 20011 is rejected before GPU upload at capacity 20000', () => {
    const bad = packet(0, 20000, 20000);
    const wire = new ArrayBuffer(92 + bad.update.bytes.length + bad.newBoids.bytes.length);
    const updateBytes = new Uint8Array(wire, 92, bad.update.bytes.length);
    const newBytes = new Uint8Array(wire, 92 + updateBytes.length, bad.newBoids.bytes.length);
    updateBytes.set(bad.update.bytes);
    newBytes.set(bad.newBoids.bytes);
    bad.update.bytes = updateBytes;
    bad.newBoids.bytes = newBytes;
    new DataView(wire).setUint16(newBytes.byteOffset + 12 * 6, 20011, true);
    const { state, writes, submissions } = makeState(undefined, 20000);
    let callbacks = 0;
    assert.throws(() => state.compute(bad, () => ++callbacks), /outside.*update.*prefix/i);
    assert.equal(callbacks, 0);
    assert.equal(writes.length, 0);
    assert.equal(submissions(), 0);
});

test('the validated upload snapshot is isolated from callback mutations to the original packet', async () => {
    const { state, writes } = makeState();
    const value = packet(0, 2, 2);
    const expectedUpdates = value.update.bytes.slice();
    const expectedNew = value.newBoids.bytes.slice();
    const expectedMatrix = value.newBoids.header.camera.inverseProjView.slice();
    state.compute(value, () => {
        // Caller-owned packet views and camera arrays must never change already validated bytes.
        value.update.bytes.fill(0);
        new DataView(value.newBoids.bytes.buffer).setUint16(0, 20011, true);
        value.newBoids.header.camera.position[0] = NaN;
        value.newBoids.header.camera.inverseProjView.fill(NaN);
        value.newBoids.header.camera.maxDepth = 0;
        value.update.header.sequence = 100;
        value.newBoids.header.sequence = 100;
    });
    await state.validateDecode();
    const uploaded = label => writes.find(([buffer]) => buffer.label === label)?.[2];
    assert.deepEqual(uploaded('network packed updates'), expectedUpdates);
    assert.deepEqual(uploaded('network packed new boids'), expectedNew);
    const uniformBytes = uploaded('network packet uniforms');
    assert.ok(uniformBytes);
    const uniformWords = new Uint32Array(uniformBytes.buffer);
    const uniformFloats = new Float32Array(uniformBytes.buffer);
    assert.deepEqual([...uniformWords.slice(0, 4)], [2, 2, 257, 0]);
    assert.deepEqual([...uniformFloats.slice(4, 8)], [0, 0, 0, 10]);
    assert.deepEqual(uniformFloats.slice(8, 24), expectedMatrix);
});

test('duplicate absolute destinations cannot race to initialize one slot', async () => {
    const { state, writes, submissions } = makeState();
    const bad = packet(0, 2, 2);
    // The encoding mode bit does not distinguish identities: both records target slot zero.
    new DataView(bad.newBoids.bytes.buffer).setUint16(6, 0, true);
    let cameraUpdates = 0;
    assert.throws(() => state.compute(bad, () => ++cameraUpdates), /duplicate|destination/i);
    assert.equal(cameraUpdates, 0);
    assert.equal(writes.length, 0);
    assert.equal(submissions(), 0);
    assert.throws(() => state.compute(packet(0)), /fresh session/);

    const validated = makeState();
    validated.state.compute(packet(0, 1, 1));
    await validated.state.validateDecode();
    const laterBad = packet(1, 2, 2);
    new DataView(laterBad.newBoids.bytes.buffer).setUint16(6, 0, true);
    assert.throws(() => validated.state.compute(laterBad), /duplicate|destination/i);
    await assert.rejects(validated.state.validateDecode(), /fresh session/i);
});

test('a replacement requires the free marker before its absolute record', () => {
    const { state, writes, submissions } = makeState();
    const bad = packet(0, 1, 1);
    bad.update.bytes.fill(0);
    assert.throws(() => state.compute(bad), /free|replacement|absolute/i);
    assert.equal(writes.length, 0);
    assert.equal(submissions(), 0);
});

test('invalid camera metadata is rejected before callbacks, writes or dispatch', () => {
    for (const corrupt of [
        camera => { camera.position[0] = NaN; },
        camera => { camera.position[1] = Infinity; },
        camera => { camera.maxDepth = 0; },
        camera => { camera.maxDepth = Infinity; },
        camera => { camera.inverseProjView[7] = NaN; },
        camera => { camera.inverseProjView = new Float32Array(15); },
    ]) {
        const { state, writes, dispatches, submissions } = makeState();
        const bad = packet(0, 1, 1);
        corrupt(bad.newBoids.header.camera);
        let callbacks = 0;
        assert.throws(() => state.compute(bad, () => ++callbacks), /camera|matrix|depth|finite|position/i);
        assert.equal(callbacks, 0);
        assert.equal(writes.length, 0);
        assert.equal(dispatches.length, 0);
        assert.equal(submissions(), 0);
    }
});

test('valid zero radial depth is an absolute initialization, not an invalid origin sentinel', async () => {
    const { state, writes, submissions } = makeState();
    const valid = packet(0, 1, 1);
    new DataView(valid.newBoids.bytes.buffer).setUint16(4, 0, true);
    assert.doesNotThrow(() => state.compute(valid));
    await state.validateDecode();
    assert.equal(submissions(), 1);
    assert.ok(writes.length >= 3);
});

test('another packet cannot overwrite pending GPU initialization validation', async () => {
    const { state, writes, submissions } = makeState();
    state.compute(packet(0, 1, 1));
    const count = writes.length;
    assert.throws(() => state.compute(packet(1)), /pending|validat|complete|in flight/i);
    assert.equal(writes.length, count);
    assert.equal(submissions(), 1);
    await state.validateDecode();
});

test('a GPU initialization failure is rejected and cannot be acknowledged as success', async () => {
    const { state } = makeState([1, 1, 0, 256]);
    state.compute(packet(0, 257));
    await assert.rejects(state.validateDecode(), /initialization failed.*256|first slot.*256/i);
    await assert.rejects(state.validateDecode(), /initialization failed|fresh session/i);
    assert.throws(() => state.compute(packet(1)), /fresh session/);
});

test('healthy decode uses its 64-byte witness and does not read back packet payloads', async () => {
    const { state, buffers, copies, submissions } = makeState();
    state.compute(packet(0, 3, 3));
    await state.validateDecode();
    assert.equal(buffers.find(buffer => buffer.label === 'network decode status').size, 64);
    assert.equal(buffers.find(buffer => buffer.label === 'network decode status readback').size, 64);
    assert.equal(submissions(), 1);
    assert.equal(copies.length, 1);
    assert.equal(copies[0].source.label, 'network decode status');
    assert.equal(copies[0].size, 64);
    assert.equal(buffers.some(buffer => buffer.label === 'network rejected input readback'), false);
});

test('a missing shader layout witness rejects success and records a version mismatch', async () => {
    const status = decodeStatus();
    status[15] = 0;
    const { state } = makeState(status);
    state.compute(packet(0, 1, 1));
    await assert.rejects(state.validateDecode(), error => {
        assert.match(error.message, /shader\/layout witness mismatch/i);
        assert.equal(error.networkDecodeAudit.classification, 'decoder-layout-witness-mismatch');
        assert.equal(error.networkDecodeAudit.layoutTag, 0);
        return true;
    });
    assert.throws(() => state.compute(packet(1)), /fresh session/);
});

test('failure audit distinguishes correct GPU bytes from a wrongly interpreted slot', async () => {
    const value = packet(0, 3, 3);
    const { state, copies, buffers, scopes, submissions } = makeState(rejectedNewStatus(value));
    state.compute(value);
    await assert.rejects(state.validateDecode(), error => {
        assert.match(error.message, /outside update prefix.*20011.*input-audit=/i);
        const audit = error.networkDecodeAudit;
        assert.equal(audit.classification, 'shader-record-interpretation-mismatch');
        assert.equal(audit.cpu.maxNewSlot, 2);
        assert.deepEqual(audit.copiedCounts, { updates: 3, newBoids: 3, capacity: 257, sequence: 0 });
        assert.ok(Object.values(audit.upload).every(value => value.matches));
        assert.equal(audit.shader.record, 1);
        assert.equal(audit.shader.slot, 20011);
        assert.equal(audit.shader.cpuModeAndSlot, 0x8001);
        assert.equal(audit.shader.copiedModeAndSlot, 0x8001);
        assert.equal(audit.shader.wordIndex, 1);
        assert.deepEqual(audit.shader.words, audit.shader.cpuWords);
        return true;
    });
    assert.equal(submissions(), 2);
    assert.deepEqual(copies.slice(1).map(copy => copy.source.label), [
        'network packet uniforms', 'network packed updates', 'network packed new boids']);
    assert.equal(buffers.find(buffer => buffer.label === 'network rejected input readback').destroyed, true);
    assert.deepEqual(scopes, []);
});

test('failure audit identifies the exact mismatched GPU upload byte without repairing a position', async () => {
    const value = packet(0, 3, 3);
    const corrupted = value.newBoids.bytes.slice();
    new DataView(corrupted.buffer).setUint16(6, 20011, true);
    const { state, buffers, writes } = makeState(rejectedNewStatus(value, { gpuBytes: corrupted }));
    state.compute(value);
    buffers.find(buffer => buffer.label === 'network packed new boids').bytes.set(corrupted);
    const uploads = writes.length;
    await assert.rejects(state.validateDecode(), error => {
        const audit = error.networkDecodeAudit;
        assert.equal(audit.classification, 'gpu-input-readback-mismatch');
        assert.equal(audit.upload.uniforms.matches, true);
        assert.equal(audit.upload.updates.matches, true);
        assert.deepEqual(audit.upload.newBoids.firstMismatch, { byte: 6, cpu: 1, gpu: 43 });
        assert.equal(audit.shader.cpuModeAndSlot, 0x8001);
        assert.equal(audit.shader.copiedModeAndSlot, 20011);
        return true;
    });
    assert.equal(writes.length, uploads, 'Failure diagnostics must not modify packet or position buffers');
    assert.throws(() => state.compute(packet(1)), /fresh session/);
});

test('failed evidence readback preserves the original initialization rejection and releases resources', async () => {
    const value = packet(0, 3, 3);
    const { state, buffers, scopes } = makeState(rejectedNewStatus(value), 257,
        { inputReadbackError: 'injected readback map failure' });
    state.compute(value);
    await assert.rejects(state.validateDecode(), error => {
        assert.match(error.message, /Network packet 0 initialization failed: absolute destination outside update prefix/);
        assert.match(error.message, /lowest affected slot 20011; rejected updates=0, rejected new boids=1, flags=32/);
        assert.equal(error.networkDecodeAudit.classification, 'input-readback-unavailable');
        assert.match(error.networkDecodeAudit.readbackError, /injected readback map failure/);
        return true;
    });
    assert.equal(buffers.find(buffer => buffer.label === 'network rejected input readback').destroyed, true);
    assert.deepEqual(scopes, []);
    assert.throws(() => state.compute(packet(1)), /fresh session/);
});

test('workgroup size and acknowledgment wire format are validated', () => {
    assert.throws(() => new NetworkBoidState(makeState().device, 257, 128), /workgroup size/);
    assert.deepEqual([...createPacketAcknowledgment(0x01020304)], [68, 79, 1, 4, 4, 3, 2, 1]);
    for (const value of [-1, 1.5, NaN, 0x100000000]) assert.throws(() => createPacketAcknowledgment(value));
});
