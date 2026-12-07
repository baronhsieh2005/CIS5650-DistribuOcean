import { NetworkStage } from '../../src/stage/networkStage.ts';
import { checkedGpuWork } from '../../src/renderers/networkDecoder.ts';
import { NetworkBoidRenderer } from '../../src/renderers/networkBoidRenderer.ts';
import { packetDecodeComputeSrc } from '../../src/shaders/shaders.ts';
import { initWebGPU } from '../../src/renderer.ts';

const canvas = document.querySelector('#probeCanvas');
const result = document.querySelector('#result');
const width = canvas.width;
const height = canvas.height;
const bytesPerRow = width * 4;
const capacity = 10;
const stateBytes = capacity * 32;
const near = 0.1;
const far = 1000;
const distance = 20;
const sy = 1 / Math.tan(Math.PI / 8);
const sx = sy / 2;
const a = -(far + near) / (far - near);
const b = -2 * far * near / (far - near);
const camera = { position: [0, -distance, 0], maxDepth: 40,
    inverseProjView: new Float32Array([
        1 / sx, 0, 0, 0, 0, 0, 1 / sy, 0,
        0, -distance / b, 0, 1 / b, 0, 1 - distance * a / b, 0, a / b,
    ]) };
let groups = 0;
const authoritativeGroups = new WeakMap();

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function pass(message) {
    ++groups;
    result.textContent += `\nPASS: ${message}`;
}

function sameBytes(left, right, message) {
    assert(left.length === right.length, `${message}: length mismatch`);
    for (let i = 0; i < left.length; ++i) assert(left[i] === right[i], `${message}: byte ${i} differs`);
}

function packet(sequence, prefix, additions = [], deltas = []) {
    const updates = new Uint8Array(prefix * 6).fill(255);
    const updateView = new DataView(updates.buffer);
    for (const [slot, x, y, z] of deltas) {
        [x, y, z].forEach((value, axis) => updateView.setInt16(slot * 6 + axis * 2, value, true));
    }
    const fresh = new Uint8Array(additions.length * 6);
    const freshView = new DataView(fresh.buffer);
    additions.forEach(([modeAndSlot, x = 160, y = 128], index) => {
        freshView.setUint16(index * 6, modeAndSlot, true);
        freshView.setUint8(index * 6 + 2, x);
        freshView.setUint8(index * 6 + 3, y);
        freshView.setUint16(index * 6 + 4, 32768, true);
    });
    return { update: { header: { sequence, byteLength: updates.length }, bytes: updates },
        newBoids: { header: { sequence, byteLength: fresh.length, camera }, bytes: fresh } };
}

async function mapped(buffer) {
    await buffer.mapAsync(GPUMapMode.READ);
    try { return new Uint8Array(buffer.getMappedRange()).slice(); }
    finally { buffer.unmap(); }
}

async function readState(device, stage, buffer) {
    return checkedGpuWork(device, async () => {
        const encoder = device.createCommandEncoder({ label: 'O3 complete state and camera readback' });
        encoder.copyBufferToBuffer(stage.boids.previousState, 0, buffer, 0, stateBytes);
        encoder.copyBufferToBuffer(stage.boids.nextState, 0, buffer, stateBytes, stateBytes);
        encoder.copyBufferToBuffer(stage.camera.buffer, 0, buffer, 2 * stateBytes, 96);
        device.queue.submit([encoder.finish()]);
        return mapped(buffer);
    });
}

function expectActive(bytes, slots, previous = false) {
    const values = new Float32Array(bytes.buffer, previous ? 0 : stateBytes, stateBytes / 4);
    for (let slot = 0; slot < capacity; ++slot) {
        const active = slots.includes(slot);
        assert(values[slot * 8 + 3] === Number(active), `Unexpected active flag at slot ${slot}`);
        if (!active) assert(values.slice(slot * 8, slot * 8 + 8).every(value => value === 0),
            `Inactive slot ${slot} retained state`);
    }
}

async function render(device, context, renderer, stage, pixels, alpha, instanceCount) {
    return checkedGpuWork(device, async () => {
        stage.interpolation.update(200 + alpha * 100);
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder({ label: 'O3 prefix versus capacity draw' });
        let group = authoritativeGroups.get(stage);
        if (!group) { group = stage.interpolation.createBindGroup(stage.boids); authoritativeGroups.set(stage, group); }
        // The full-capacity reference reads authoritative state, never a presentation bank's stale tail.
        renderer.draw(encoder, stage.boids.nextState, instanceCount, stage.camera.viewport(width, height),
            stage.camera.bindGroup, group);
        encoder.copyTextureToBuffer({ texture }, { buffer: pixels, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        return mapped(pixels);
    });
}

async function compareDraws(device, context, renderer, stage, pixels, requireVisible = false) {
    // Deterministic I1 endpoints and midpoint; these are not measured arrival times.
    stage.interpolation.complete(100);
    stage.interpolation.complete(200);
    for (const alpha of [0, 0.5, 1]) {
        const prefix = await render(device, context, renderer, stage, pixels, alpha, stage.drawCount);
        const full = await render(device, context, renderer, stage, pixels, alpha, stage.slotCapacity);
        sameBytes(prefix, full, `Prefix and capacity images at alpha ${alpha}`);
        if (requireVisible && alpha === 1) {
            const clear = await render(device, context, renderer, stage, pixels, alpha, 0);
            assert(prefix.some((value, index) => value !== clear[index]),
                'Known visible view-encoded boid produced only the clear image');
        }
    }
}

async function run() {
    const device = await initWebGPU();
    const context = canvas.getContext('webgpu');
    assert(context, 'WebGPU canvas unavailable');
    const uncaptured = [];
    device.addEventListener('uncapturederror', event => uncaptured.push(event.error.message));
    let stage, renderer, pixels, states;
    try {
        await checkedGpuWork(device, async () => {
            context.configure({ device, format: 'rgba8unorm', alphaMode: 'opaque',
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
            pixels = device.createBuffer({ size: bytesPerRow * height,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            states = device.createBuffer({ size: 2 * stateBytes + 96,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        });
        stage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc);
        assert(!stage.renderable && stage.drawState.completedSequence === null, 'Unpublished stage became renderable');
        await checkedGpuWork(device, async () => {
            renderer = new NetworkBoidRenderer(device, context, canvas, stage.camera, 'rgba8unorm', stage.interpolation);
        });

        const cases = [
            { packet: packet(0, 8, [[0], [0x8007, 0, 255]]), slots: [0, 7], requireVisible: true,
                message: 'sparse view and polar slots use prefix 8 rather than live count 2 or capacity 10' },
            { packet: packet(1, 2, [[1, 64, 128]], [[0, 1024, 0, 0]]), slots: [0, 1],
                message: 'shrinking prefix clears the old high slot and retains capacity-wide previous state' },
            { packet: packet(2, 0), slots: [],
                message: 'empty completed packet publishes zero and clears all current state' },
            { packet: packet(3, 10, [[9]]), slots: [9],
                message: 'growth reaches the last allocated slot after an empty generation' },
            { packet: packet(4, 10, [[0x8009, 0, 255]]), slots: [9],
                message: 'same-slot polar replacement uses the new position without inherited motion' },
            { packet: packet(5, 1, [[0]]), slots: [0],
                message: 'second shrink clears the reused tail without changing allocation capacity' },
            { packet: packet(6, 1, [], [[0, 0, 0, 0]]), slots: [0],
                message: 'zero new-record payload retains the existing slot and I1 pixel equivalence' },
        ];
        let previousSlots = [];
        for (const item of cases) {
            const previousPublication = stage.presentation;
            const pending = stage.decode(item.packet);
            assert(stage.presentation === previousPublication, 'Decode changed the completed publication before GPU success');
            assert(stage.renderable === Boolean(previousPublication), 'Completed state did not remain drawable during decode');
            await pending;
            const prefix = item.packet.update.header.byteLength / 6;
            assert(stage.drawCount === prefix && stage.slotCapacity === capacity, 'Completed draw bound or capacity mismatch');
            assert(stage.drawState.completedSequence === item.packet.update.header.sequence, 'Wrong published sequence');
            assert(stage.drawState.status === (prefix ? 'ready' : 'empty'), 'Empty generation status mismatch');
            const values = await readState(device, stage, states);
            expectActive(values, item.slots);
            expectActive(values, previousSlots, true);
            const beforeDraw = values.slice();
            await compareDraws(device, context, renderer, stage, pixels, item.requireVisible);
            sameBytes(beforeDraw, await readState(device, stage, states), 'Presentation changed authoritative state or camera');
            previousSlots = item.slots;
            pass(item.message);
        }

        for (const mode of [0, 0x8000]) {
            const invalidStage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc);
            await invalidStage.decode(packet(0, 1, [[0]]));
            const before = await readState(device, invalidStage, states);
            const invalid = packet(1, 1, [[mode | 9]]);
            invalid.newBoids.header.camera = { ...camera, inverseProjView: new Float32Array(16) };
            let rejected = false;
            try { await invalidStage.decode(invalid); }
            catch (error) {
                assert(/outside the update slot prefix/.test(error.message), 'Destination rejection did not precede camera update');
                rejected = true;
            }
            assert(rejected, 'New slot outside the declared prefix was accepted');
            assert(!invalidStage.renderable && invalidStage.drawCount === 1 && invalidStage.drawState.completedSequence === 0,
                'Rejected packet changed the completed publication');
            sameBytes(before, await readState(device, invalidStage, states), 'Rejected packet changed GPU state or camera');
            invalidStage.dispose();
        }
        pass('view and polar out-of-prefix destinations reject before camera/state mutation');
        await device.queue.onSubmittedWorkDone();
        assert(uncaptured.length === 0, uncaptured.join('\n'));
        result.textContent += `\nAll ${groups} draw-bound GPU test groups passed`;
        result.dataset.status = 'passed';
    } finally {
        renderer?.destroy();
        stage?.dispose();
        pixels?.destroy();
        states?.destroy();
        context.unconfigure();
        device.destroy();
    }
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.stack ?? error}`;
    result.dataset.status = 'failed';
});
