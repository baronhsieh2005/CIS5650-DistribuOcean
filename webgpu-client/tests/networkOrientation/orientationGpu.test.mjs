import { NetworkStage } from '../../src/stage/networkStage.ts';
import { checkedGpuWork, createNetworkDecoder, decodeNetworkPacket } from '../../src/renderers/networkDecoder.ts';
import { NETWORK_GEOMETRY_SCALE } from '../../src/config.ts';
import { networkOrientationSrc, networkBoidRenderSrc, packetDecodeComputeSrc } from '../../src/shaders/shaders.ts';
import mathProbeSource from './orientation_probe.wgsl?raw';
import poseProbeSource from './pose_probe.wgsl?raw';
import { add, cross, determinant, directionErrorDegrees, dot, initialFrame, length,
    nlerpReference, quaternion, quaternionErrorDegrees, quaternionMatrix, randomDirection,
    scale, seededRandom, transform, transportedFrame, unit } from './orientationReference.mjs';

const result = document.querySelector('#result');
const exportButton = document.querySelector('#export');
const report = { version: 1, variant: 'b2-orientation-gpu-v1', complete: false, groups: [],
    measurements: {}, userAgent: navigator.userAgent, error: null };
globalThis.networkOrientationReport = report;
const zero = [0, 0, 0, 0];
const defaultOrientation = [0.5, 0.5, 0.5, 0.5];
const forwardAxis = [0, 0, 1];
const free = [-1, -1, -1];
const capacity = 258;
const cameraDistance = 20, sy = 1 / Math.tan(Math.PI / 8), sx = sy / 2;
const nearPlane = 0.1, far = 1000, projectionA = -(far + nearPlane) / (far - nearPlane);
const projectionB = -2 * far * nearPlane / (far - nearPlane);
const camera = { position: [0, -cameraDistance, 0], maxDepth: 40,
    inverseProjView: new Float32Array([1 / sx, 0, 0, 0, 0, 0, 1 / sy, 0,
        0, -cameraDistance / projectionB, 0, 1 / projectionB,
        0, 1 - cameraDistance * projectionA / projectionB, 0, projectionA / projectionB]) };

function assert(condition, message) { if (!condition) throw new Error(message); }
function near(actual, expected, label, tolerance = 0.0002) {
    assert(Number.isFinite(actual) && Math.abs(actual - expected) <= tolerance,
        `${label}: ${actual} != ${expected} (tolerance ${tolerance})`);
}
function nearVector(actual, expected, label, tolerance) {
    expected.forEach((value, i) => near(actual[i], value, `${label}[${i}]`, tolerance));
}
function exact(actual, expected, label) {
    assert(actual.length === expected.length && actual.every((value, i) => value === expected[i]), label);
}
function pass(name, details) {
    report.groups.push({ name, status: 'passed', ...(details ? { details } : {}) });
    result.textContent += `\nPASS: ${name}`;
}
function updateMax(name, value) { report.measurements[name] = Math.max(report.measurements[name] ?? 0, value); }

function rotation(q, expectedForward, label) {
    q.forEach(value => assert(Number.isFinite(value), `${label}: nonfinite quaternion`));
    const normError = Math.abs(length(q) - 1);
    assert(normError <= 0.0001, `${label}: quaternion norm error ${normError}`);
    updateMax('maxQuaternionNormError', normError);
    const matrix = quaternionMatrix(q);
    near(determinant(matrix), 1, `${label}: determinant`, 0.0001);
    const x = transform(matrix, [1, 0, 0]), y = transform(matrix, [0, 1, 0]), z = transform(matrix, forwardAxis);
    near(dot(x, y), 0, `${label}: x.y`, 0.0001);
    nearVector(cross(x, y), z, `${label}: right handed`, 0.0001);
    if (expectedForward) {
        const error = directionErrorDegrees(z, expectedForward);
        assert(error <= 0.1, `${label}: forward error ${error} degrees`);
        updateMax('maxForwardErrorDegrees', error);
    }
    return matrix;
}

async function compile(device, code, entryPoint) {
    const module = device.createShaderModule({ label: `B2 ${entryPoint}`, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter(message => message.type === 'error');
    assert(errors.length === 0, errors.map(message => `${message.lineNum}:${message.linePos} ${message.message}`).join('\n'));
    return device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint } });
}

async function mapped(buffer) {
    await buffer.mapAsync(GPUMapMode.READ);
    try { return new Uint8Array(buffer.getMappedRange()).slice(); }
    finally { buffer.unmap(); }
}

function packedMath(cases) {
    const bytes = new ArrayBuffer(cases.length * 64), values = new Float32Array(bytes), words = new Uint32Array(bytes);
    cases.forEach((item, index) => {
        values.set(item.previous ?? zero, index * 16);
        values.set(item.current ?? zero, index * 16 + 4);
        values.set(item.direction ?? [0, 0, 0], index * 16 + 8);
        values[index * 16 + 11] = item.factor ?? 0;
        words[index * 16 + 12] = item.operation;
    });
    return bytes;
}

async function sampleMath(device, pipeline, cases, path = false) {
    const bytes = packedMath(cases), size = bytes.byteLength;
    const inputs = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const outputs = device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
        return await checkedGpuWork(device, async () => {
            device.queue.writeBuffer(inputs, 0, bytes);
            const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
                { binding: 0, resource: { buffer: inputs } }, { binding: 1, resource: { buffer: outputs } },
            ] });
            const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
            pass.setPipeline(pipeline); pass.setBindGroup(0, group);
            pass.dispatchWorkgroups(path ? 1 : Math.ceil(cases.length / 64)); pass.end();
            encoder.copyBufferToBuffer(outputs, 0, readback, 0, size);
            device.queue.submit([encoder.finish()]);
            return new Float32Array((await mapped(readback)).buffer);
        });
    } finally { inputs.destroy(); outputs.destroy(); readback.destroy(); }
}

function inspectMath(values, cases) {
    cases.forEach((item, index) => {
        const q = Array.from(values.subarray(index * 16, index * 16 + 4));
        if (item.unknown) { exact(q, zero, `${item.name}: unknown sentinel changed`); return; }
        const matrix = rotation(q, item.directionExpected, item.name);
        nearVector(values.subarray(index * 16 + 4, index * 16 + 7), transform(matrix, forwardAxis), `${item.name}: GPU forward`);
        nearVector(values.subarray(index * 16 + 8, index * 16 + 11), transform(matrix, [0, 1, 0]), `${item.name}: GPU up`);
        nearVector(values.subarray(index * 16 + 12, index * 16 + 15), transform(matrix, [1, 0, 0]), `${item.name}: GPU side`);
        if (item.expectedMatrix) matrix.forEach((value, axis) => near(value, item.expectedMatrix[axis], `${item.name}: CPU frame ${axis}`, 0.0005));
        if (item.expectedQuaternion) {
            const error = quaternionErrorDegrees(q, item.expectedQuaternion);
            assert(error < 0.1, `${item.name}: orientation error ${error} degrees`);
            updateMax('maxInterpolationErrorDegrees', error);
        }
        if (item.operation === 1 && item.previous && length(item.previous) > 0) {
            assert(dot(q, item.previous) >= -0.000001, `${item.name}: stored quaternion sign changed`);
        }
    });
}

async function mathTests(device) {
    const source = `${networkOrientationSrc}\n${mathProbeSource}`;
    const pipeline = await checkedGpuWork(device, () => compile(device, source, 'probeOrientation'));
    const random = seededRandom();
    const directions = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        unit([1e-5, 0, 1]), unit([0, 1e-5, -1]), unit([0.002, 0, 1]), unit([0, 0.002, -1]),
        ...Array.from({ length: 256 }, () => randomDirection(random))];
    const initial = directions.map((direction, i) => ({ operation: 0, name: `initial ${i}`, direction,
        directionExpected: direction, ...(1 - direction[2] ** 2 > 0.00001 ? { expectedMatrix: initialFrame(direction) } : {}) }));
    initial.push({ operation: 0, name: 'zero initialization', direction: [0, 0, 0], unknown: true },
        { operation: 0, name: 'near-zero initialization', direction: [1e-8, 0, 0], unknown: true },
        { operation: 0, name: 'accepted small direction', direction: [2e-6, 0, 0], directionExpected: [1, 0, 0] });
    inspectMath(await sampleMath(device, pipeline, initial), initial);
    pass('production initialization: signed axes, poles, random frames and unknown sentinel', { cases: initial.length });

    const turns = Array.from({ length: 256 }, (_, i) => {
        const previous = quaternion(randomDirection(random), (random() * 2 - 1) * Math.PI);
        const direction = randomDirection(random), old = quaternionMatrix(previous);
        return { operation: 1, name: `transport ${i}`, previous, direction, directionExpected: direction,
            ...(dot(transform(old, forwardAxis), direction) > -0.99 ? { expectedMatrix: transportedFrame(old, direction) } : {}) };
    });
    turns.push({ operation: 1, name: 'zero movement holds known', previous: [1, 0, 0, 0], direction: [0, 0, 0], expectedQuaternion: [1, 0, 0, 0] },
        { operation: 1, name: 'near-zero movement holds known', previous: [1, 0, 0, 0], direction: [0, 1e-8, 0], expectedQuaternion: [1, 0, 0, 0] },
        { operation: 1, name: 'zero movement keeps unknown', previous: zero, direction: [0, 0, 0], unknown: true });
    inspectMath(await sampleMath(device, pipeline, turns), turns);
    pass('production transport matches independent matrix rotations and holds zero movement', { cases: turns.length });

    const reversals = [];
    const old = quaternion([1, 2, 3], 1.2), oldMatrix = quaternionMatrix(old), oldForward = transform(oldMatrix, forwardAxis);
    const oldX = transform(oldMatrix, [1, 0, 0]), oldY = transform(oldMatrix, [0, 1, 0]);
    for (let plane = 0; plane < 8; ++plane) {
        const tangent = add(scale(oldX, Math.cos(plane * Math.PI / 4)), scale(oldY, Math.sin(plane * Math.PI / 4)));
        for (const epsilon of [0, 1e-7, 1e-6, 1e-5, 1e-4, 0.0005, 0.001, 0.0013, 0.0015, 0.002, 0.003, 0.01, 0.05]) {
            const direction = unit(add(scale(oldForward, -1), scale(tangent, epsilon)));
            reversals.push({ operation: 1, name: `reversal plane ${plane} epsilon ${epsilon}`, previous: old,
                direction, directionExpected: direction, plane });
        }
    }
    const reversed = await sampleMath(device, pipeline, reversals); inspectMath(reversed, reversals);
    let previousQ, previousPlane;
    reversals.forEach((item, i) => {
        const q = Array.from(reversed.subarray(i * 16, i * 16 + 4));
        if (item.plane === previousPlane) updateMax('reversalSweepMaxEndpointRotationStepDegrees', quaternionErrorDegrees(previousQ, q));
        previousQ = q; previousPlane = item.plane;
    });
    pass('production exact/near reversal endpoints and threshold sweeps in eight planes', {
        cases: reversals.length, rollContinuityAtReversal: 'measured, not asserted; turning path is ambiguous' });

    const blends = [];
    for (const angle of [0, 0.01, Math.PI / 2, Math.PI * 0.9, Math.PI - 1e-5]) {
        const a = quaternion([1, 2, 0.5], 0.6), b = quaternion([0, 1, 0], angle);
        for (const factor of [0, 0.25, 0.5, 0.75, 1]) for (const sign of [1, -1]) {
            const current = scale(b, sign);
            blends.push({ operation: 2, name: `NLERP ${angle}/${factor}/${sign}`, previous: a, current, factor,
                expectedQuaternion: nlerpReference(a, current, factor) });
        }
    }
    blends.push({ operation: 2, name: 'unknown to valid', previous: zero, current: [1, 0, 0, 0], factor: 0.25, expectedQuaternion: [1, 0, 0, 0] },
        { operation: 2, name: 'valid to unknown default', previous: [0, 0, 0, 1], current: zero, factor: 0.5, expectedQuaternion: defaultOrientation },
        { operation: 2, name: 'negative factor clamps to previous', previous: [0, 0, 0, 1], current: [1, 0, 0, 0], factor: -1, expectedQuaternion: [0, 0, 0, 1] },
        { operation: 2, name: 'late factor clamps to current', previous: [0, 0, 0, 1], current: [1, 0, 0, 0], factor: 2, expectedQuaternion: [1, 0, 0, 0] },
        { operation: 3, name: 'unknown default', current: zero, expectedQuaternion: defaultOrientation },
        { operation: 3, name: 'valid half turn is not unknown', current: [0, 1, 0, 0], expectedQuaternion: [0, 1, 0, 0] });
    inspectMath(await sampleMath(device, pipeline, blends), blends);
    pass('production shortest-arc NLERP, q/-q, endpoints and unknown/default rules', { cases: blends.length });

    const pathPipeline = await checkedGpuWork(device, () => compile(device, source, 'probeOrientationPath'));
    const path = Array.from({ length: 4096 }, (_, i) => {
        const theta = Math.PI / 2 + 8 * Math.PI * i / 4095;
        const direction = unit([Math.sin(theta), 0.15 * Math.sin(3 * theta), Math.cos(theta)]);
        return { name: `path ${i}`, operation: 1, direction, directionExpected: direction };
    });
    const pathResult = await sampleMath(device, pathPipeline, path, true); inspectMath(pathResult, path);
    let frame = initialFrame(path[0].direction);
    for (let i = 1; i < path.length; ++i) frame = transportedFrame(frame, path[i].direction);
    nearVector(pathResult.subarray(pathResult.length - 8, pathResult.length - 5), transform(frame, [0, 1, 0]), 'long-path transported up', 0.003);
    pass('production 4096-step transport retains finite proper frames across repeated pole passages', { steps: path.length });
}

function packet(sequence, count, deltas = [], additions = []) {
    const bytes = new Uint8Array(count * 6).fill(255), updateView = new DataView(bytes.buffer);
    for (const [slot, ...delta] of deltas) delta.forEach((value, axis) => updateView.setInt16(slot * 6 + axis * 2, value, true));
    const newBytes = new Uint8Array(additions.length * 6), newView = new DataView(newBytes.buffer);
    additions.forEach(([slot, x, y, depth = 32768], i) => {
        newView.setUint16(i * 6, slot, true); newView.setUint8(i * 6 + 2, x); newView.setUint8(i * 6 + 3, y); newView.setUint16(i * 6 + 4, depth, true);
    });
    return { update: { header: { sequence, byteLength: bytes.byteLength }, bytes },
        newBoids: { header: { sequence, byteLength: newBytes.byteLength, camera }, bytes: newBytes } };
}

function initializedPosition(modeAndSlot, first, second, depth = 32768) {
    const radius = depth * camera.maxDepth / 65535;
    if (modeAndSlot & 0x8000) {
        const azimuth = first * Math.PI * 2 / 255, elevation = second * Math.PI / 255 - Math.PI / 2;
        return add(camera.position, scale([Math.cos(elevation) * Math.cos(azimuth), Math.cos(elevation) * Math.sin(azimuth), Math.sin(elevation)], radius));
    }
    return add(camera.position, scale(unit([(2 * first / 255 - 1) / sx, 1, (2 * second / 255 - 1) / sy]), radius));
}

async function readBuffers(device, buffers) {
    const total = buffers.reduce((sum, item) => sum + item.size, 0);
    const readback = device.createBuffer({ size: total, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
        return await checkedGpuWork(device, async () => {
            const encoder = device.createCommandEncoder(); let offset = 0;
            for (const item of buffers) { encoder.copyBufferToBuffer(item.buffer, 0, readback, offset, item.size); offset += item.size; }
            device.queue.submit([encoder.finish()]); return mapped(readback);
        });
    } finally { readback.destroy(); }
}

const slotQ = (state, slot) => Array.from(state.subarray(slot * 8 + 4, slot * 8 + 8));

async function decoderTests(device) {
    const stage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc);
    const expected = Array.from({ length: capacity }, () => [0, 0, 0, 0]);
    let sequence = 0, previousState;
    async function update(count, deltas = [], additions = []) {
        const deltaMap = new Map(deltas.map(([slot, ...value]) => [slot, value]));
        const oldPositions = expected.map(value => value.slice());
        for (let slot = 0; slot < capacity; ++slot) {
            const delta = slot < count ? deltaMap.get(slot) ?? free : free;
            if (delta.every((value, axis) => value === free[axis])) expected[slot] = [0, 0, 0, 0];
            else expected[slot] = [...expected[slot].slice(0, 3).map((value, axis) => Math.fround(value + delta[axis] / 1024)), 1];
        }
        const newSlots = new Set();
        for (const record of additions) {
            const slot = record[0] & 0x7fff; expected[slot] = [...initializedPosition(...record).map(Math.fround), 1]; newSlots.add(slot);
        }
        await stage.decode(packet(sequence++, count, deltas, additions));
        const stateBytes = capacity * 32, mapBytes = capacity * 4;
        const bytes = await readBuffers(device, [{ buffer: stage.boids.previousState, size: stateBytes },
            { buffer: stage.boids.nextState, size: stateBytes }, { buffer: stage.boids.newBoidMap, size: mapBytes }]);
        const previous = new Float32Array(bytes.buffer, 0, capacity * 8);
        const current = new Float32Array(bytes.buffer, stateBytes, capacity * 8);
        const map = new Uint32Array(bytes.buffer, stateBytes * 2, capacity);
        for (let slot = 0; slot < capacity; ++slot) {
            nearVector(current.subarray(slot * 8, slot * 8 + 4), expected[slot], `packet ${sequence - 1} slot ${slot} position`);
            nearVector(previous.subarray(slot * 8, slot * 8 + 4), oldPositions[slot], `packet ${sequence - 1} previous slot ${slot}`);
            assert(map[slot] === Number(newSlots.has(slot)), `packet ${sequence - 1}: map retained a prior generation at slot ${slot}`);
            if (!expected[slot][3]) exact(slotQ(current, slot), zero, `Inactive slot ${slot} retained orientation`);
        }
        if (previousState) exact(Array.from(previous), Array.from(previousState), 'Previous complete state differs from preceding authoritative generation');
        assert(stage.presentation.drawBound === count, 'Published draw bound is not the validated prefix');
        if (count) {
            const published = await readBuffers(device, [{ buffer: stage.presentation.boids.previousState, size: count * 32 },
                { buffer: stage.presentation.boids.nextState, size: count * 32 }, { buffer: stage.presentation.boids.newBoidMap, size: count * 4 }]);
            exact(published.subarray(0, count * 32), bytes.subarray(0, count * 32), 'O2 previous position/q prefix mismatch');
            exact(published.subarray(count * 32, count * 64), bytes.subarray(stateBytes, stateBytes + count * 32), 'O2 current position/q prefix mismatch');
            exact(published.subarray(count * 64), bytes.subarray(stateBytes * 2, stateBytes * 2 + count * 4), 'O2 published map mismatch');
        }
        previousState = current.slice(); return current;
    }
    try {
        let state = await update(capacity, [], [[0, 110, 128], [0x8001, 0, 255], [0x80ff, 80, 90], [0x8100, 120, 130], [0x8101, 150, 180]]);
        for (const slot of [0, 1, 255, 256, 257]) exact(slotQ(state, slot), zero, 'Initialization acquired a fictional heading');
        state = await update(capacity, [[0, 1024, -512, 32], [1, 0, 0, 0], [255, 1024, 0, 0], [256, 1024, 0, 0], [257, 0, 0, 0]]);
        for (const slot of [0, 1, 255, 256, 257]) exact(slotQ(state, slot), zero, 'First following correction incorrectly established heading');
        state = await update(capacity, [[0, 0, 0, 0], [1, 0, 1024, 0], [255, 0, 0, 1024], [256, 1024, 0, 0], [257, 0, -1024, 0]]);
        exact(slotQ(state, 0), zero, 'Zero displacement acquired orientation');
        for (const [slot, direction] of [[1, [0, 1, 0]], [255, [0, 0, 1]], [256, [1, 0, 0]], [257, [0, -1, 0]]]) rotation(slotQ(state, slot), direction, `acquired slot ${slot}`);
        pass('production decoder: both new encodings, first-update suppression and zero-first-update consumption');

        const beforeHold = state;
        state = await update(capacity, [[0, 1024, 512, 256], [1, 4, 0, 0], [255, -1, -1, -2], [256, -32768, 0, 0], [257, 0, 0, 32767]]);
        rotation(slotQ(state, 0), [1024, 512, 256], 'late valid heading');
        for (const slot of [1, 255, 256, 257]) exact(slotQ(state, slot), slotQ(beforeHold, slot), `Deadband/rail slot ${slot} changed orientation`);
        const beforeZero = state;
        state = await update(capacity, [[0, 0, 0, 0], [1, 3, 3, 0], [255, 32767, 0, 0], [256, 0, -32768, 0], [257, 0, 32767, 0]]);
        rotation(slotQ(state, 1), [3, 3, 0], 'Euclidean deadband accepted diagonal');
        for (const slot of [0, 255, 256, 257]) exact(slotQ(state, slot), slotQ(beforeZero, slot), `Zero/rail slot ${slot} changed orientation`);
        const beforeLastRail = state;
        state = await update(capacity, [[0, 0, 0, 0], [1, 0, 0, 0], [255, 0, 0, -32768], [256, 0, 0, 0], [257, 0, 0, 0]]);
        for (const slot of [0, 1, 255, 256, 257]) exact(slotQ(state, slot), slotQ(beforeLastRail, slot), `Final signed-rail hold changed slot ${slot}`);
        pass('production heading holds: zero, four-step threshold, escaped free marker and signed rails; positions still decode');

        state = await update(capacity, [[0, 512, 0, 0], [1, 0, 1024, 0]], [[0x8000, 10, 200], [256, 80, 180]]);
        exact(slotQ(state, 0), zero, 'Active-slot reuse retained previous body');
        exact(slotQ(state, 256), zero, 'View-record reuse retained previous body');
        state = await update(2, [[0, 0, 0, 0], [1, 0, 0, 1024]]);
        exact(slotQ(state, 0), zero, 'Reused slot first zero update must remain unknown');
        state = await update(capacity, [[0, 0, 0, 0], [1, 0, 0, 0]], [[0x80ff, 90, 120], [0x8100, 100, 160], [0x8101, 200, 180]]);
        state = await update(capacity, [[0, 0, 0, 0], [1, 0, 0, 0], [255, 0, 0, 0], [256, 0, 0, 0], [257, 0, 0, 0]]);
        state = await update(capacity, [[0, 0, 0, 0], [1, 0, 0, 0], [255, -1024, 0, 0], [256, 0, -1024, 0], [257, 0, 0, -1024]]);
        for (const [slot, direction] of [[255, [-1, 0, 0]], [256, [0, -1, 0]], [257, [0, 0, -1]]]) rotation(slotQ(state, slot), direction, `grown slot ${slot}`);
        state = await update(0); exact(Array.from(state), Array(capacity * 8).fill(0), 'Empty prefix retained state');
        state = await update(2, [], [[0x8001, 40, 80]]);
        state = await update(2, [[1, 32767, 0, 0]]); exact(slotQ(state, 1), zero, 'First rail update acquired heading');
        state = await update(2, [[1, 0, 1024, 0]]); rotation(slotQ(state, 1), [0, 1, 0], 'heading after consumed first rail');
        pass('production slot lifecycle and O2 q copies: reuse, sparse prefix, 255/256/257, shrink/empty/regrowth');
    } finally { stage.dispose(); }

    const full = await NetworkStage.create(device, 20000, packetDecodeComputeSrc);
    try {
        await full.decode(packet(0, 20000, [], [[0x8000 | 19999, 40, 80]]));
        await full.decode(packet(1, 20000, [[19999, 1024, 0, 0]]));
        await full.decode(packet(2, 20000, [[19999, 1024, 0, 0]]));
        const bytes = await readBuffers(device, [{ buffer: full.presentation.boids.nextState, size: 20000 * 32 }]);
        const state = new Float32Array(bytes.buffer);
        assert(full.drawCount === 20000, 'Full prefix was compacted to occupancy');
        rotation(slotQ(state, 19999), [1, 0, 0], 'last 20k slot');
        for (let slot = 0; slot < 19999; ++slot) exact(Array.from(state.subarray(slot * 8, slot * 8 + 8)), Array(8).fill(0), `Sparse hole ${slot} acquired state`);
        pass('production full 20,000-slot sparse prefix preserves original slot indexing');
    } finally { full.dispose(); }

    // Direct decoder callers bypass NetworkStage's camera reconstruction checks.
    // Exercise the existing shader guard without changing its position/map policy.
    const direct = await createNetworkDecoder(device, 1, packetDecodeComputeSrc);
    try {
        await decodeNetworkPacket(device, direct, packet(0, 1, [], [[0x8000, 0, 255]]));
        await decodeNetworkPacket(device, direct, packet(1, 1, [[0, 1024, 0, 0]]));
        await decodeNetworkPacket(device, direct, packet(2, 1, [[0, 1024, 0, 0]]));
        const before = new Float32Array((await readBuffers(device, [{ buffer: direct.nextState, size: 32 }])).buffer);
        rotation(slotQ(before, 0), [1, 0, 0], 'pre-degenerate orientation');
        const malformedCamera = packet(3, 1, [[0, 0, 0, 0]], [[0, 128, 128]]);
        malformedCamera.newBoids.header.camera = { ...camera, inverseProjView: new Float32Array(16) };
        await decodeNetworkPacket(device, direct, malformedCamera);
        const after = new Float32Array((await readBuffers(device, [{ buffer: direct.nextState, size: 32 }])).buffer);
        exact(slotQ(after, 0), zero, 'Degenerate new record retained a previous occupant orientation');
        exact(Array.from(after.subarray(0, 4)), Array.from(before.subarray(0, 4)), 'Existing degenerate-position guard changed');
        pass('direct decoder degenerate new-record guard resets orientation without altering its position policy');
    } finally { direct.destroy(); }
}

async function poseTests(device) {
    const count = 8, stateSize = count * 32, outputSize = count * 64;
    const pipeline = await checkedGpuWork(device, () => compile(device, `${networkBoidRenderSrc}\n${poseProbeSource}`, 'probeSelectedPose'));
    const previous = device.createBuffer({ size: stateSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const current = device.createBuffer({ size: stateSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const map = device.createBuffer({ size: count * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    const alpha = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const output = device.createBuffer({ size: outputSize, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const readback = device.createBuffer({ size: outputSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    try {
        await checkedGpuWork(device, async () => {
            const previousValues = new Float32Array(count * 8), currentValues = new Float32Array(count * 8), newMap = new Uint32Array(count);
            const q = quaternion([0, 1, 0], Math.PI / 2), identityQ = [0, 0, 0, 1];
            const oldQ = [identityQ, zero, identityQ, identityQ, zero, identityQ, q, identityQ];
            const newQ = [q, q, zero, q, zero, zero, scale(q, -1), [1, 0, 0, 0]];
            for (let slot = 0; slot < count; ++slot) {
                previousValues.set([slot, 2, 3, slot === 4 ? 0 : 1, ...oldQ[slot]], slot * 8);
                currentValues.set([slot + 10, 22, 33, slot === 5 ? 0 : 1, ...newQ[slot]], slot * 8);
            }
            newMap[3] = 1;
            device.queue.writeBuffer(previous, 0, previousValues); device.queue.writeBuffer(current, 0, currentValues); device.queue.writeBuffer(map, 0, newMap);
            const emptyGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [] });
            const interpolationGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [
                { binding: 0, resource: { buffer: previous } }, { binding: 1, resource: { buffer: map } }, { binding: 2, resource: { buffer: alpha } },
            ] });
            const outputGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(2), entries: [
                { binding: 0, resource: { buffer: current } }, { binding: 1, resource: { buffer: output } },
            ] });
            for (const factor of [0, 0.25, 0.5, 0.75, 1]) {
                device.queue.writeBuffer(alpha, 0, new Float32Array([factor, 0, 0, 0]));
                const encoder = device.createCommandEncoder(), compute = encoder.beginComputePass();
                compute.setPipeline(pipeline); compute.setBindGroup(0, emptyGroup); compute.setBindGroup(1, interpolationGroup); compute.setBindGroup(2, outputGroup);
                compute.dispatchWorkgroups(1); compute.end(); encoder.copyBufferToBuffer(output, 0, readback, 0, outputSize);
                device.queue.submit([encoder.finish()]);
                const values = new Float32Array((await mapped(readback)).buffer);
                for (let slot = 0; slot < count; ++slot) {
                    const continuous = slot !== 3 && slot !== 4 && slot !== 5;
                    const t = continuous ? factor : 1;
                    const position = [slot + 10 * t, 2 + 20 * t, 3 + 30 * t];
                    let orientation = length(newQ[slot]) ? newQ[slot] : defaultOrientation;
                    if (continuous && length(oldQ[slot]) && length(newQ[slot])) orientation = nlerpReference(oldQ[slot], newQ[slot], factor);
                    nearVector(values.subarray(slot * 16, slot * 16 + 4), [...position, slot === 5 ? 0 : 1], `pose ${slot}/${factor}`);
                    const selectedQ = Array.from(values.subarray(slot * 16 + 4, slot * 16 + 8));
                    rotation(selectedQ, null, `pose q ${slot}/${factor}`);
                    assert(quaternionErrorDegrees(selectedQ, orientation) < 0.1, `Selected quaternion differs at ${slot}/${factor}`);
                    const matrix = quaternionMatrix(orientation);
                    nearVector(values.subarray(slot * 16 + 8, slot * 16 + 11),
                        add(position, transform(matrix, scale([1, 0.2, 0.4], NETWORK_GEOMETRY_SCALE))), `world vertex ${slot}/${factor}`);
                    nearVector(values.subarray(slot * 16 + 12, slot * 16 + 15), transform(matrix, unit([0.2, 0.5, 0.3])), `world normal ${slot}/${factor}`);
                }
            }
        });
        pass('production pose helper: unknown rotation retains I1 xyz, identity guards, same factor, scale once and normal rotation');
    } finally { for (const buffer of [previous, current, map, alpha, output, readback]) buffer.destroy(); }
}

async function run() {
    assert(navigator.gpu, 'WebGPU unavailable');
    const adapter = await navigator.gpu.requestAdapter(); assert(adapter, 'WebGPU adapter unavailable');
    report.adapter = adapter.info ? { vendor: adapter.info.vendor, architecture: adapter.info.architecture,
        description: adapter.info.description, device: adapter.info.device } : null;
    const device = await adapter.requestDevice(), uncaptured = [];
    let deviceLoss = null;
    void device.lost.then(info => { deviceLoss = info; });
    device.addEventListener('uncapturederror', event => uncaptured.push(event.error.message));
    try {
        await mathTests(device);
        await decoderTests(device);
        await poseTests(device);
        await device.queue.onSubmittedWorkDone();
        assert(uncaptured.length === 0, uncaptured.join('\n'));
        assert(deviceLoss === null, `WebGPU device lost: ${deviceLoss?.message}`);
        assert(report.groups.length === 11, `Only ${report.groups.length} of 11 GPU groups completed`);
        report.complete = true;
        result.textContent += `\nAll ${report.groups.length} B2 network orientation GPU groups passed`;
        result.dataset.status = 'passed';
    } finally { device.destroy(); }
}

exportButton.addEventListener('click', () => {
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const anchor = document.createElement('a'); anchor.href = url; anchor.download = 'b2-orientation-gpu-results.json'; anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
});
run().catch(error => {
    report.error = error.stack ?? String(error);
    result.textContent += `\nFAIL: ${report.error}`; result.dataset.status = 'failed';
}).finally(() => { exportButton.disabled = false; });
