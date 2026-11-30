import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';
import { compareReferences, comparisonSvg } from './compareReferences.mjs';

const require = createRequire(import.meta.url);
const { NetworkBenchmark, makeClientReference, captureClientReference, summarizeSamples } = require(resolve('.r3-test/client/diagnostics/networkDiagnostics.js'));
const { receiveNetworkMessage } = require(resolve('.r3-test/client/network/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.r3-test/client/network/cudaPacket.js'));
const host = JSON.parse(readFileSync('.r3-test/host-fixture.json', 'utf8'));
const wire = Uint8Array.from(Buffer.from(host.wireHex, 'hex'));
let packet;
setNetworkPacketCallback(value => { packet = value; });
receiveNetworkMessage(wire.buffer, host.slotCapacity);
const values = new Float32Array(24);
values.set([0.01, 0, 0, 1], 0);
values.set([0, 0.51, 0, 1], 16);
const uniforms = new Float32Array(24);
uniforms.set([1,0,0,0, 0,1,0,0, 0,0,0.5,0, 0,0,0.5,1]);
const fixture = () => makeClientReference(0, packet, 3, values, uniforms);

test('C++ serialized reference matches client wire, slots and matrix conversion', () => {
    const client = fixture();
    const { report, hostPoints, clientPoints } = compareReferences(host, client);
    assert.equal(report.exactWireMatch, true);
    assert.equal(report.activeSlotsMatch, true);
    assert.equal(report.matched, 2);
    assert.ok(Math.abs(report.compressionWorldUnits.mean - 0.01) < 1e-6);
    assert.ok(report.decoderWorldUnits.max < 1e-7);
    assert.equal(report.cameraOnlyNdcXY.max, 0);
    assert.ok(report.combinedNdcXY.max < 1e-7);
    assert.equal(report.clipDisagreements, 0);
    assert.equal(hostPoints.length, 2);
    assert.equal(clientPoints.length, 2);
    assert.equal(comparisonSvg(hostPoints, clientPoints).match(/<circle/g).length, 4);
});

test('different wire, sequence or camera cannot be compared', () => {
    const client = fixture();
    assert.throws(() => compareReferences(host, { ...client, cameraIndex: 1 }), /cameraIndex/);
    const altered = client.wireHex.slice(0, -2) + '01';
    assert.throws(() => compareReferences(host, { ...client, wireHex: altered }), /wireHex/);
    assert.throws(() => compareReferences(host, { ...client, sequence: 8 }), /wire sequence/);
    assert.throws(() => compareReferences(host, { ...client, rows: [client.rows[0], client.rows[0]] }), /duplicate slot/);
});

test('detects missing and unexpected slots and independent numerical errors', () => {
    const client = fixture();
    client.rows = [[0, 0.11, 0, 0], [1, 0.2, 0, 0]];
    client.projection[12] = 0.2;
    const { report } = compareReferences(host, client);
    assert.deepEqual(report.missing, [2]);
    assert.deepEqual(report.unexpected, [1]);
    assert.equal(report.activeSlotsMatch, false);
    assert.ok(Math.abs(report.decoderWorldUnits.max - 0.1) < 1e-7);
    assert.ok(Math.abs(report.cameraOnlyNdcXY.max - 0.2) < 1e-7);
    assert.ok(Math.abs(report.combinedNdcXY.max - 0.3) < 1e-7);
});

test('readback validates active flags, finite values and original wire views', () => {
    const bad = new Float32Array(values);
    bad[3] = 2;
    assert.throws(() => makeClientReference(0, packet, 3, bad, uniforms), /active flag/);
    bad[3] = 1;
    bad[0] = NaN;
    assert.throws(() => makeClientReference(0, packet, 3, bad, uniforms), /Nonfinite/);
    assert.throws(() => makeClientReference(0, { ...packet, update: { ...packet.update, bytes: packet.update.bytes.slice() } }, 3, values, uniforms), /original N1/);
});

test('GPU capture uses the production state and uniform buffers, checks scopes and frees staging memory', async () => {
    globalThis.GPUBufferUsage = { COPY_DST: 8, MAP_READ: 1 };
    globalThis.GPUMapMode = { READ: 1 };
    const state = {}, camera = {}, events = [];
    const data = new Float32Array(48);
    data.set(values); data.set(uniforms, 24);
    const buffer = { async mapAsync() { events.push('map'); }, getMappedRange() { return data.buffer; }, unmap() { events.push('unmap'); }, destroy() { events.push('destroy'); } };
    const device = {
        pushErrorScope(value) { events.push(value); }, async popErrorScope() { events.push('pop'); return null; },
        createBuffer(descriptor) { assert.equal(descriptor.size, 192); assert.equal(descriptor.usage, 9); return buffer; },
        createCommandEncoder() { return { copyBufferToBuffer(...args) { events.push(args); }, finish() { return {}; } }; },
        queue: { submit() { events.push('submit'); } },
    };
    const result = await captureClientReference(device, { slotCapacity: 3, boids: { nextState: state }, camera: { buffer: camera } }, 0, packet);
    assert.deepEqual(result, fixture());
    assert.deepEqual(events, ['internal','out-of-memory','validation', [state,0,buffer,0,96], [camera,0,buffer,96,96], 'submit','map','unmap','destroy','pop','pop','pop']);
    buffer.mapAsync = async () => { throw new Error('map failure'); };
    await assert.rejects(captureClientReference(device, { slotCapacity: 3, boids: { nextState: state }, camera: { buffer: camera } }, 0, packet), /map failure/);
    assert.equal(events.filter(event => event === 'destroy').length, 2);
});

test('benchmark excludes warmup and post-window events, reports independent rates and percentiles', () => {
    const b = new NetworkBenchmark(100, 1000);
    b.start(0, false);
    b.packet(99, 90, 200);
    b.packet(100, 90, 100);
    b.packet(150, 140, 200);
    b.packet(250, 220, 300);
    b.packet(1100, 1090, 900);
    b.frame('submit', 100); b.frame('submit', 120); b.frame('complete', 125);
    const r = b.report(1200);
    assert.equal(r.complete, true); assert.equal(r.elapsedMs, 1000);
    assert.equal(r.decodedPacketsPerSecond, 3); assert.equal(r.applicationBytesPerSecond, 600);
    assert.equal(r.decodeCompletionIntervalMs.p95, 100);
    assert.equal(r.decodeCallbackMs.p95, 30); assert.equal(r.submittedFramesPerSecond, 2); assert.equal(r.completedFramesPerSecond, 1);
    assert.deepEqual(summarizeSamples([]), { count:0, mean:null, p50:null, p95:null, max:null });
});

test('benchmark flags overlapping hidden intervals and early termination, not warmup-only hiding', () => {
    const b = new NetworkBenchmark(100, 1000);
    b.start(0, true); b.visibility(false, 50);
    assert.equal(b.report(150).hiddenDuringRun, false);
    b.visibility(true, 200); assert.equal(b.report(250).hiddenDuringRun, true);
    b.visibility(false, 300); b.stop(400);
    b.packet(401, 390, 100);
    const r = b.report(5000);
    assert.equal(r.hiddenDuringRun, true); assert.equal(r.complete, false); assert.equal(r.elapsedMs, 300); assert.equal(r.decodedPackets, 0);
    const c = new NetworkBenchmark(100, 1000); c.start(0, false); c.visibility(true, 50);
    assert.equal(c.report(150).hiddenDuringRun, true);
});
