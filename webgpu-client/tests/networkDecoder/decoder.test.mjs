import { NetworkBoidState } from '../../src/renderers/networkBoidState.ts';
import { createPacketAcknowledgment } from '../../src/network/sessionWire.ts';
import { packetDecodeComputeSrc as shaderSource } from '../../src/shaders/shaders.ts';

const result = document.querySelector('#result');
const capacity = 257;
const identity = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
const camera = { position: [0, 0, 0], inverseProjView: identity, maxDepth: 10 };

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function near(actual, expected, message) {
    assert(Number.isFinite(actual) && Math.abs(actual - expected) < 0.0001, `${message}: ${actual} != ${expected}`);
}

function expectThrows(fn, message) {
    let threw = false;
    try { fn(); } catch { threw = true; }
    assert(threw, message);
}

function makeUpdates(count, deltas = []) {
    const bytes = new Uint8Array(count * 6).fill(255);
    const view = new DataView(bytes.buffer);
    for (const [slot, x, y, z] of deltas) {
        view.setInt16(slot * 6, x, true);
        view.setInt16(slot * 6 + 2, y, true);
        view.setInt16(slot * 6 + 4, z, true);
    }
    return bytes;
}

function makeNew(records) {
    const bytes = new Uint8Array(records.length * 6);
    const view = new DataView(bytes.buffer);
    records.forEach(([modeAndSlot, a, b, depth], i) => {
        const offset = i * 6;
        view.setUint16(offset, modeAndSlot, true);
        view.setUint8(offset + 2, a);
        view.setUint8(offset + 3, b);
        view.setUint16(offset + 4, depth, true);
    });
    return bytes;
}

function packet(sequence, updates, records = []) {
    const fresh = makeNew(records);
    return {
        update: { header: { sequence, byteLength: updates.byteLength }, bytes: updates },
        newBoids: { header: { sequence, byteLength: fresh.byteLength, camera }, bytes: fresh },
    };
}

async function readState(device, buffer) {
    const readback = device.createBuffer({ size: capacity * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const encoder = device.createCommandEncoder();
    encoder.copyBufferToBuffer(buffer, 0, readback, 0, readback.size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    readback.destroy();
    return values;
}

async function run() {
    assert(navigator.gpu, 'WebGPU unavailable');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'WebGPU adapter unavailable');
    const device = await adapter.requestDevice();
    const errors = [];
    device.addEventListener('uncapturederror', event => errors.push(event.error.message));
    device.pushErrorScope('validation');
    const module = device.createShaderModule({ code: shaderSource });
    const info = await module.getCompilationInfo();
    assert(!info.messages.some(message => message.type === 'error'), info.messages.map(message => message.message).join('\n'));
    const makeState = async () => {
        const state = new NetworkBoidState(device, capacity);
        const makePipeline = entryPoint => device.createComputePipelineAsync({
            layout: state.pipelineLayout, compute: { module, entryPoint },
        });
        state.setComputePipelines({
            copyNextToPrevious: await makePipeline('copyNextToPrevious'),
            applyUpdates: await makePipeline('applyUpdates'),
            applyNewBoids: await makePipeline('applyNewBoids'),
        });
        return state;
    };
    const state = await makeState();
    state.compute(packet(0, makeUpdates(capacity), [[0, 0, 0, 65535], [0x8001, 0, 255, 65535], [0x8100, 0, 255, 65535]]));
    let values = await readState(device, state.nextState);
    near(values[0], -10 / Math.sqrt(3), 'View X');
    near(values[1], -10 / Math.sqrt(3), 'View Y');
    near(values[2], 10 / Math.sqrt(3), 'View Z');
    near(values[3], 1, 'View active');
    near(values[10], 10, 'Polar Z');
    near(values[11], 1, 'Polar active');
    near(values[256 * 8 + 3], 1, 'Second workgroup active');
    assert(values.slice(4, 8).every(value => value === 0), 'New boid has an inferred orientation');
    result.textContent += '\nPASS: view/polar decode and initialization across workgroups';

    state.compute(packet(1, makeUpdates(2, [[0, 1024, -512, 0], [1, 0, 0, 0]])));
    values = await readState(device, state.nextState);
    const previous = await readState(device, state.previousState);
    near(values[0], -10 / Math.sqrt(3) + 1, 'Delta X');
    near(values[1], -10 / Math.sqrt(3) - 0.5, 'Delta Y');
    assert(values.slice(4, 8).every(value => value === 0), 'First correction established an unreliable orientation');
    assert(values.slice(256 * 8, 257 * 8).every(value => value === 0), 'Trailing slot was not cleared');
    near(previous[256 * 8 + 3], 1, 'Previous state retained');
    state.compute(packet(2, makeUpdates(2, [[0, 1024, -512, 0], [1, 0, 0, 0]])));
    values = await readState(device, state.nextState);
    near(values[0], -10 / Math.sqrt(3) + 2, 'Second delta X');
    near(values[1], -10 / Math.sqrt(3) - 1, 'Second delta Y');
    const [qx, qy, qz, qw] = values.slice(4, 8);
    near(Math.hypot(qx, qy, qz, qw), 1, 'Quaternion unit norm');
    // Independent expansion of q * local +Z * inverse(q).
    near(2 * (qx * qz + qw * qy), 1 / Math.sqrt(1.25), 'Quaternion forward X');
    near(2 * (qy * qz - qw * qx), -0.5 / Math.sqrt(1.25), 'Quaternion forward Y');
    near(1 - 2 * (qx * qx + qy * qy), 0, 'Quaternion forward Z');
    result.textContent += '\nPASS: signed deltas, first-correction hold, quaternion heading, trailing removal and previous state';

    state.compute(packet(3, makeUpdates(2, [[1, 0, 0, 0]]), [[0x8000, 0, 255, 32768]]));
    values = await readState(device, state.nextState);
    near(values[2], 10 * 32768 / 65535, 'Reassigned slot absolute position');
    near(values[3], 1, 'Reassigned slot active');
    assert(values.slice(4, 8).every(value => value === 0), 'Reassigned slot inherited old orientation');
    state.compute(packet(4, makeUpdates(1, [[0, 0, 0, 0]])));
    values = await readState(device, state.nextState);
    near(values[11], 0, 'Trailing slot 1 inactive');
    state.compute(packet(5, makeUpdates(0)));
    values = await readState(device, state.nextState);
    assert(values.every(value => value === 0), 'Empty update left stale state');
    result.textContent += '\nPASS: same-slot reuse, shrinking and zero-length updates';

    expectThrows(() => state.compute(packet(7, makeUpdates(0))), 'Missing sequence was accepted');
    expectThrows(() => state.compute(packet(6, makeUpdates(0))), 'Failed baseline was reused');
    const duplicate = await makeState();
    duplicate.compute(packet(0, makeUpdates(0)));
    expectThrows(() => duplicate.compute(packet(0, makeUpdates(0))), 'Duplicate accepted');
    const first = await makeState();
    expectThrows(() => first.compute(packet(1, makeUpdates(0))), 'Nonzero first packet accepted');
    const mismatch = await makeState();
    const bad = packet(0, makeUpdates(0));
    bad.newBoids.header.sequence = 1;
    expectThrows(() => mismatch.compute(bad), 'Mismatched header sequence accepted');
    const invalid = await makeState();
    expectThrows(() => invalid.compute(packet(0, new Uint8Array(5))), 'Partial record accepted');
    expectThrows(() => new NetworkBoidState(device, capacity, 128), 'Incorrect workgroup size accepted');
    result.textContent += '\nPASS: sequence, record-count and workgroup validation';

    const ack = createPacketAcknowledgment(0x01020304);
    assert(Array.from(ack).join(',') === '68,79,1,4,4,3,2,1', 'ACK layout incorrect');
    expectThrows(() => createPacketAcknowledgment(-1), 'Invalid ACK sequence accepted');
    expectThrows(() => createPacketAcknowledgment(0x100000000), 'Out-of-range ACK accepted');
    await device.queue.onSubmittedWorkDone();
    const validationError = await device.popErrorScope();
    assert(!validationError, validationError?.message);
    assert(errors.length === 0, errors.join('\n'));
    result.textContent += '\nPASS: acknowledgment wire bytes and no GPU validation errors\nAll 5 network decoder test groups passed';
    result.dataset.status = 'passed';
    device.destroy();
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.stack ?? error}`;
    result.dataset.status = 'failed';
});
