import { NetworkStage } from '../../src/stage/networkStage.ts';
import { checkedGpuWork } from '../../src/renderers/networkDecoder.ts';
import { NetworkBoidRenderer } from '../../src/renderers/networkBoidRenderer.ts';
import { packetDecodeComputeSrc } from '../../src/shaders/shaders.ts';
import { initWebGPU } from '../../src/renderer.ts';

const canvas = document.querySelector('#probeCanvas');
const result = document.querySelector('#result');
const width = canvas.width, height = canvas.height;
const bytesPerRow = width * 4;
const capacity = 10;
const stateBytes = capacity * 32;
const mapBytes = capacity * 4;
const readbackBytes = stateBytes * 2 + mapBytes + 96;
const near = 0.1, far = 1000, distance = 20;
const sy = 1 / Math.tan(Math.PI / 8), sx = sy / 2;
const a = -(far + near) / (far - near), b = -2 * far * near / (far - near);
const camera = { position: [0, -distance, 0], maxDepth: 40,
    inverseProjView: new Float32Array([
        1 / sx, 0, 0, 0, 0, 0, 1 / sy, 0,
        0, -distance / b, 0, 1 / b, 0, 1 - distance * a / b, 0, a / b,
    ]) };
const timing = { completionTime: 100, interval: 100 };
let groups = 0;

function assert(condition, message) { if (!condition) throw new Error(message); }
function pass(message) { ++groups; result.textContent += `\nPASS: ${message}`; }
function sameBytes(left, right, message) {
    assert(left.length === right.length, `${message}: byte count differs`);
    for (let i = 0; i < left.length; ++i) assert(left[i] === right[i], `${message}: byte ${i} differs`);
}
function differentBytes(left, right, message) {
    assert(left.some((value, i) => value !== right[i]), message);
}
function deferred() {
    let resolve;
    const promise = new Promise(yes => { resolve = yes; });
    return { promise, resolve };
}

function packet(sequence, prefix, additions = [], deltas = []) {
    const updates = new Uint8Array(prefix * 6).fill(255);
    const updateView = new DataView(updates.buffer);
    for (const [slot, x, y, z] of deltas) {
        [x, y, z].forEach((value, axis) => updateView.setInt16(slot * 6 + axis * 2, value, true));
    }
    const fresh = new Uint8Array(additions.length * 6);
    const newView = new DataView(fresh.buffer);
    additions.forEach(([slot, x = 160, y = 128], index) => {
        newView.setUint16(index * 6, slot, true);
        newView.setUint8(index * 6 + 2, x);
        newView.setUint8(index * 6 + 3, y);
        newView.setUint16(index * 6 + 4, 32768, true);
    });
    return { update: { header: { sequence, byteLength: updates.length }, bytes: updates },
        newBoids: { header: { sequence, byteLength: fresh.length, camera }, bytes: fresh } };
}

// Only the test's CPU publication wait is delayed. Real commands still execute on the real queue.
function publicationGate(device) {
    let gate;
    const queue = new Proxy(device.queue, { get(target, property) {
        if (property === 'onSubmittedWorkDone') return () => {
            const done = target.onSubmittedWorkDone();
            const current = gate;
            return current ? done.then(() => current.promise) : done;
        };
        const value = Reflect.get(target, property, target);
        return typeof value === 'function' ? value.bind(target) : value;
    } });
    const proxy = new Proxy(device, { get(target, property) {
        if (property === 'queue') return queue;
        const value = Reflect.get(target, property, target);
        return typeof value === 'function' ? value.bind(target) : value;
    } });
    return { device: proxy,
        hold() { assert(!gate, 'Publication gate already held'); gate = deferred(); },
        release() { const current = gate; gate = undefined; current?.resolve(); } };
}

async function mapped(buffer) {
    await buffer.mapAsync(GPUMapMode.READ);
    try { return new Uint8Array(buffer.getMappedRange()).slice(); }
    finally { buffer.unmap(); }
}

async function readBundle(device, state, hostCamera, readback) {
    return checkedGpuWork(device, async () => {
        const encoder = device.createCommandEncoder({ label: 'O2 generation readback' });
        encoder.copyBufferToBuffer(state.previousState, 0, readback, 0, stateBytes);
        encoder.copyBufferToBuffer(state.nextState, 0, readback, stateBytes, stateBytes);
        encoder.copyBufferToBuffer(state.newBoidMap, 0, readback, 2 * stateBytes, mapBytes);
        encoder.copyBufferToBuffer(hostCamera.buffer, 0, readback, 2 * stateBytes + mapBytes, 96);
        device.queue.submit([encoder.finish()]);
        return mapped(readback);
    });
}

function comparePrefix(snapshot, authoritative, bound) {
    for (const [offset, stride, name] of [[0, 32, 'previous'], [stateBytes, 32, 'current'], [2 * stateBytes, 4, 'new map']]) {
        sameBytes(snapshot.subarray(offset, offset + bound * stride),
            authoritative.subarray(offset, offset + bound * stride), `Published ${name} prefix`);
    }
    sameBytes(snapshot.subarray(2 * stateBytes + mapBytes), authoritative.subarray(2 * stateBytes + mapBytes),
        'Published camera uniforms');
}

async function draw(device, context, renderer, stage, state, group, hostCamera, count, pixels, alpha = 1) {
    return checkedGpuWork(device, async () => {
        stage.interpolation.update(100 + alpha * 100, timing);
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder({ label: 'O2 completed generation draw' });
        renderer.draw(encoder, state.nextState, count, hostCamera.viewport(width, height), hostCamera.bindGroup, group);
        encoder.copyTextureToBuffer({ texture }, { buffer: pixels, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        return mapped(pixels);
    });
}

async function drawPublished(device, context, renderer, stage, pixels, alpha = 1) {
    const generation = stage.presentation;
    assert(generation, 'No completed presentation');
    return draw(device, context, renderer, stage, generation.boids, generation.interpolationBindGroup,
        generation.camera, generation.drawBound, pixels, alpha);
}

async function compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback) {
    const generation = stage.presentation;
    const snapshot = await readBundle(device, generation.boids, generation.camera, readback);
    const authoritative = await readBundle(device, stage.boids, stage.camera, readback);
    comparePrefix(snapshot, authoritative, generation.drawBound);
    for (const alpha of [0, 0.5, 1]) {
        const published = await drawPublished(device, context, renderer, stage, pixels, alpha);
        // Full-capacity comparison uses the authoritative buffers, never a stale presentation tail.
        const reference = await draw(device, context, renderer, stage, stage.boids, authoritativeGroup,
            stage.camera, capacity, pixels, alpha);
        sameBytes(published, reference, `Bank prefix versus authoritative image at alpha ${alpha}`);
    }
    sameBytes(authoritative, await readBundle(device, stage.boids, stage.camera, readback),
        'Rendering changed authoritative positions, slot identity or camera');
}

async function runMode(device, context, pixels, readback, enabled) {
    const gate = publicationGate(device);
    let stage, renderer;
    try {
        stage = await NetworkStage.create(gate.device, capacity, packetDecodeComputeSrc, enabled);
        assert(!stage.renderable && !stage.presentation, 'Uninitialized bank became drawable');
        await checkedGpuWork(device, async () => {
            renderer = new NetworkBoidRenderer(device, context, canvas, stage.camera, 'rgba8unorm', stage.interpolation);
        });
        const authoritativeGroup = stage.interpolation.createBindGroup(stage.boids);
        await stage.decode(packet(0, 8, [[0], [0x8003, 0, 255], [7, 64, 128]]));
        const first = stage.presentation;
        const before = await readBundle(device, first.boids, first.camera, readback);
        const visible = await drawPublished(device, context, renderer, stage, pixels);
        const clear = await draw(device, context, renderer, stage, first.boids, first.interpolationBindGroup,
            first.camera, 0, pixels);
        differentBytes(visible, clear, 'Visible fixture rendered only background');
        await compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback);

        gate.hold();
        const pending = stage.decode(packet(1, 2, [[1, 96, 128]], [[0, 0, 0, 6144]]));
        await device.queue.onSubmittedWorkDone();
        assert(stage.presentation === first && stage.renderable, 'Pending decode replaced the completed generation');
        assert(stage.drawState.status === 'ready' && stage.drawState.decodingSequence === 1,
            'Decode status hid a valid presentation');
        const authoritative = await readBundle(device, stage.boids, stage.camera, readback);
        differentBytes(before.subarray(stateBytes, 2 * stateBytes), authoritative.subarray(stateBytes, 2 * stateBytes),
            'Fixture did not advance authoritative current state');
        for (let frame = 0; frame < 3; ++frame) {
            sameBytes(before, await readBundle(device, first.boids, first.camera, readback),
                'Pending decode mutated the bank still being rendered');
            sameBytes(visible, await drawPublished(device, context, renderer, stage, pixels),
                'A pending generation changed the last completed image');
        }
        gate.release(); await pending;
        assert(stage.presentation.bank !== first.bank && stage.presentation.sequence === 1, 'Second bank did not publish');
        differentBytes(visible, await drawPublished(device, context, renderer, stage, pixels),
            'Completed changed generation did not change the image');
        await compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback);
        pass(`I1 ${enabled ? 'on' : 'off'}: actual decode advances while three draws retain the prior bank, then shrink publishes`);

        const second = stage.presentation;
        const oldImage = await drawPublished(device, context, renderer, stage, pixels);
        gate.hold();
        const empty = stage.decode(packet(2, 0));
        await device.queue.onSubmittedWorkDone();
        assert(stage.presentation === second, 'Empty candidate published before completion');
        sameBytes(oldImage, await drawPublished(device, context, renderer, stage, pixels), 'Pending removal blanked old fish');
        gate.release(); await empty;
        assert(stage.presentation.bank === first.bank && stage.drawCount === 0, 'Empty bank reuse published the wrong bound');
        sameBytes(clear, await drawPublished(device, context, renderer, stage, pixels), 'Completed empty state drew stale tail');
        const growth = packet(3, 10, [[9, 160, 128]]);
        gate.hold();
        const growing = stage.decode(growth);
        await device.queue.onSubmittedWorkDone();
        assert(stage.drawCount === 0 && stage.drawState.status === 'empty', 'Growth changed the old empty publication');
        sameBytes(clear, await drawPublished(device, context, renderer, stage, pixels), 'Pending growth exposed future fish');
        gate.release(); await growing;
        await compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback);
        differentBytes(clear, await drawPublished(device, context, renderer, stage, pixels), 'Last-slot growth was not drawn');
        pass(`I1 ${enabled ? 'on' : 'off'}: bank reuse, empty publication and growth to the last slot preserve prefix ownership`);

        await stage.decode(packet(4, 10, [[9, 64, 176]]));
        const reused = await drawPublished(device, context, renderer, stage, pixels, 1);
        for (const alpha of [0, 0.5, 1]) {
            sameBytes(reused, await drawPublished(device, context, renderer, stage, pixels, alpha),
                'Reused slot blended from a different occupant');
        }
        await compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback);
        await stage.decode(packet(5, 1, [[0, 160, 128]]));
        await compareAuthoritative(device, context, renderer, stage, authoritativeGroup, pixels, readback);
        pass(`I1 ${enabled ? 'on' : 'off'}: reused slots bypass interpolation and a second shrink cannot resurrect bank tails`);

        const prior = stage.presentation;
        gate.hold();
        const stopping = stage.decode(packet(6, 2, [[1, 96, 128]]));
        const stopped = stopping.then(() => false, () => true);
        await device.queue.onSubmittedWorkDone();
        stage.dispose();
        assert(!stage.presentation && !stage.renderable, 'Disposed stage retained drawable presentation');
        gate.release();
        assert(await stopped, 'Cancelled decode completed successfully');
        assert(stage.drawState.completedSequence === prior.sequence, 'Late decode published after disposal');
        stage.dispose();
        pass(`I1 ${enabled ? 'on' : 'off'}: stop during delayed publication prevents a late generation`);
    } finally {
        gate.release();
        renderer?.destroy();
        stage?.dispose();
    }
}

async function run() {
    const device = await initWebGPU();
    const context = canvas.getContext('webgpu');
    assert(context, 'WebGPU canvas unavailable');
    const uncaptured = [];
    device.addEventListener('uncapturederror', event => uncaptured.push(event.error.message));
    let pixels, readback;
    try {
        await checkedGpuWork(device, async () => {
            context.configure({ device, format: 'rgba8unorm', alphaMode: 'opaque',
                usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
            pixels = device.createBuffer({ size: bytesPerRow * height,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            readback = device.createBuffer({ size: readbackBytes,
                usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        });
        await runMode(device, context, pixels, readback, false);
        await runMode(device, context, pixels, readback, true);
        await device.queue.onSubmittedWorkDone();
        assert(uncaptured.length === 0, uncaptured.join('\n'));
        pass('no reported WebGPU validation or uncaptured errors');
        result.textContent += `\nAll ${groups} presentation GPU test groups passed`;
        result.dataset.status = 'passed';
    } finally {
        pixels?.destroy(); readback?.destroy();
        context.unconfigure(); device.destroy();
    }
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.stack ?? error}`;
    result.dataset.status = 'failed';
});
