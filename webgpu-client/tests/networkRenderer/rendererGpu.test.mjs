import { NetworkStage } from '../../src/stage/networkStage.ts';
import { checkedGpuWork } from '../../src/renderers/networkDecoder.ts';
import { BoidRenderer } from '../../src/renderers/boidRenderer.ts';
import { packetDecodeComputeSrc } from '../../src/shaders/shaders.ts';
import { initWebGPU } from '../../src/renderer.ts';

const canvas = document.querySelector('#probeCanvas');
const result = document.querySelector('#result');
const width = canvas.width;
const height = canvas.height;
const bytesPerRow = width * 4;
const capacity = 4;
const aspect = 2;
const cameraDistance = 20;
const near = 0.1;
const far = 1000;
const sy = 1 / Math.tan(Math.PI / 8);
const sx = sy / aspect;
const a = -(far + near) / (far - near);
const b = -2 * far * near / (far - near);
const camera = {
    position: [0, -cameraDistance, 0],
    inverseProjView: new Float32Array([
        1 / sx, 0, 0, 0,
        0, 0, 1 / sy, 0,
        0, -cameraDistance / b, 0, 1 / b,
        0, 1 - cameraDistance * a / b, 0, a / b,
    ]),
    maxDepth: 40,
};
const radial = 32768;
const free = [-1, -1, -1];

function assert(condition, message) {
    if (!condition) throw new Error(message);
}

function packet(sequence, updates, additions) {
    const updateBytes = new Uint8Array(updates.length * 6);
    const updateView = new DataView(updateBytes.buffer);
    updates.forEach((delta, i) => delta.forEach((value, axis) => updateView.setInt16(i * 6 + axis * 2, value, true)));
    const newBytes = new Uint8Array(additions.length * 6);
    const newView = new DataView(newBytes.buffer);
    additions.forEach(([slot, x, y], i) => {
        newView.setUint16(i * 6, slot, true);
        newView.setUint8(i * 6 + 2, x);
        newView.setUint8(i * 6 + 3, y);
        newView.setUint16(i * 6 + 4, radial, true);
    });
    return {
        update: { header: { sequence, byteLength: updateBytes.byteLength }, bytes: updateBytes },
        newBoids: { header: { sequence, byteLength: newBytes.byteLength, camera }, bytes: newBytes },
    };
}

function expectedPosition(x, y) {
    const ray = [(2 * x / 255 - 1) / sx, 1, (2 * y / 255 - 1) / sy];
    const scale = radial * camera.maxDepth / 65535 / Math.hypot(...ray);
    return ray.map((value, axis) => value * scale + camera.position[axis]);
}

function project(position) {
    const depth = position[1] + cameraDistance;
    const viewportHeight = width / aspect;
    return [width * (sx * position[0] / depth + 1) / 2,
        (height - viewportHeight) / 2 + viewportHeight * (1 - sy * position[2] / depth) / 2];
}

function drawn(bytes, x, y) {
    const offset = Math.floor(y) * bytesPerRow + Math.floor(x) * 4;
    return bytes[offset] > 35 || bytes[offset + 1] > 35 || bytes[offset + 2] > 35;
}

function expectAt(bytes, position, visible, message) {
    const [x, y] = project(position);
    assert(drawn(bytes, x, y) === visible, `${message} at (${x.toFixed(1)}, ${y.toFixed(1)})`);
}

function expectLetterbox(bytes) {
    for (let y = 0; y < height; ++y) {
        if (y >= height / 4 && y < height * 3 / 4) continue;
        for (let x = 0; x < width; ++x) assert(!drawn(bytes, x, y), 'Geometry escaped the fitted viewport');
    }
}

async function render(device, context, renderer, stage, readback) {
    assert(stage.renderable && stage.camera.ready, 'Stage must be renderable after successful decoding');
    return checkedGpuWork(device, async () => {
        const texture = context.getCurrentTexture();
        const encoder = device.createCommandEncoder({ label: 'network boid render probe' });
        renderer.draw(encoder, stage.boids.nextState, stage.drawCount, stage.camera.viewport(width, height),
            stage.camera.bindGroup);
        encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow }, [width, height]);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        try {
            return new Uint8Array(readback.getMappedRange()).slice();
        } finally {
            readback.unmap();
        }
    });
}

async function run() {
    const device = await initWebGPU();
    const context = canvas.getContext('webgpu');
    assert(context, 'WebGPU canvas unavailable');
    let renderer, stage;
    let readback;
    try {
        const format = 'rgba8unorm';
        await checkedGpuWork(device, async () => {
            context.configure({ device, format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
                alphaMode: 'opaque' });
            readback = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
        });
        stage = await NetworkStage.create(device, capacity, packetDecodeComputeSrc);
        assert(!stage.renderable, 'Stage unexpectedly renderable before first packet');
        await checkedGpuWork(device, async () => {
            renderer = new BoidRenderer(device, context, canvas, stage.camera, format);
        });
        const right = expectedPosition(192, 128);
        const left = expectedPosition(63, 128);

        await stage.decode(packet(0, [free, free, free], [[0, 192, 128], [2, 63, 128]]));
        let bytes = await render(device, context, renderer, stage, readback);
        expectAt(bytes, right, true, 'Missing active right boid');
        expectAt(bytes, left, true, 'Missing active left boid');
        expectAt(bytes, [0, 0, 0], false, 'Inactive slot produced a phantom boid at the origin');
        expectAt(bytes, [right[0] + 1.1, right[1], right[2]], true, 'New boid did not use right-facing fallback');
        expectLetterbox(bytes);
        result.textContent += '\nPASS: decoded active instances, inactive-slot clipping and initial orientation';

        await stage.decode(packet(1, [[0, 0, 2048]], []));
        const moved = [right[0], right[1], right[2] + 2];
        bytes = await render(device, context, renderer, stage, readback);
        expectAt(bytes, moved, true, 'Missing moved boid');
        expectAt(bytes, right, false, 'Old position still rendered');
        expectAt(bytes, left, false, 'Removed trailing slot still rendered');
        expectAt(bytes, [0, 0, 0], false, 'Removed slot produced phantom geometry');
        expectAt(bytes, [moved[0], moved[1], moved[2] + 1.1], true, 'Direction did not follow upward delta');
        expectAt(bytes, [moved[0] + 1.1, moved[1], moved[2]], false, 'Boid did not rotate away from right-facing fallback');
        expectLetterbox(bytes);
        result.textContent += '\nPASS: movement direction, trailing removal and host viewport';

        await stage.decode(packet(2, [], []));
        bytes = await render(device, context, renderer, stage, readback);
        for (let y = 0; y < height; ++y) {
            for (let x = 0; x < width; ++x) assert(!drawn(bytes, x, y), 'Empty state produced geometry');
        }
        result.textContent += '\nPASS: empty packet clears all visible instances';

        await stage.decode(packet(3, [free], [[0, 63, 128]]));
        bytes = await render(device, context, renderer, stage, readback);
        expectAt(bytes, left, true, 'Reused slot did not render');
        expectAt(bytes, moved, false, 'Reused slot retained old position');
        expectAt(bytes, [left[0] + 1.1, left[1], left[2]], true, 'Reused slot did not reset its direction');
        expectAt(bytes, [0, 0, 0], false, 'Unexpected inactive geometry');
        expectLetterbox(bytes);
        result.textContent += '\nPASS: slot reuse and new-boid orientation';
        result.textContent += '\nAll 4 network renderer GPU test groups passed';
        result.dataset.status = 'passed';
    } finally {
        renderer?.destroy();
        stage?.dispose();
        readback?.destroy();
        context.unconfigure();
        device.destroy();
    }
}

run().catch(error => {
    result.textContent += `\nFAIL: ${error.message ?? error}`;
    result.dataset.status = 'failed';
});
