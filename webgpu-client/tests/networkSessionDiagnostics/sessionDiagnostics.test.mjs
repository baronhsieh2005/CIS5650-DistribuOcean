import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { SessionDiagnostics } = require(resolve('.xr-test/client/diagnostics/sessionDiagnostics.js'));
const { NetworkBenchmark } = require(resolve('.xr-test/client/diagnostics/networkDiagnostics.js'));

function state(overrides = {}) {
    return { phase: 'streaming', queuedPackets: 0, processingPacket: false, processingSequence: null,
        nextExpectedSequence: 0, socketReadyState: 1, socketBufferedBytes: 0, ...overrides };
}

function network(diagnostics, type, time, fields = {}, overrides = {}) {
    diagnostics.network({ type, time, state: state(overrides), ...fields });
}

function completePacket(diagnostics, sequence, time) {
    network(diagnostics, 'simulation-received', time, { rawSequence: sequence, byteLength: 92 });
    network(diagnostics, 'packet-queued', time, {}, { queuedPackets: 1 });
    const processing = { processingPacket: true, processingSequence: sequence };
    network(diagnostics, 'packet-parsed', time + 1, { sequence }, processing);
    network(diagnostics, 'packet-callback-started', time + 2, { sequence }, processing);
    diagnostics.decodeStarted(sequence, time + 3);
    diagnostics.decodeCompleted(sequence, time + 7);
    network(diagnostics, 'packet-callback-completed', time + 8, { sequence }, processing);
    network(diagnostics, 'ack-sent', time + 9, { sequence }, { ...processing, nextExpectedSequence: sequence + 1 });
}

function submitFrame(diagnostics, time, drawnViews = 1, viewCount = 1) {
    diagnostics.xrEvent({ type: 'callback-entered', time });
    diagnostics.xrEvent({ type: 'tracked-pose', time: time + 1 });
    diagnostics.xrEvent({ type: 'frame-submitted', time: time + 2, drawnViews, viewCount });
}

test('lifetime startup evidence survives a stop before the R3 warmup finishes', () => {
    const diagnostics = new SessionDiagnostics(100);
    const benchmark = new NetworkBenchmark();
    benchmark.start(200, false);
    network(diagnostics, 'start-received', 200);
    completePacket(diagnostics, 0, 300);
    benchmark.packet(307, 303, 92);
    submitFrame(diagnostics, 320);
    benchmark.frame('submit', 322);
    benchmark.frame('complete', 325);
    benchmark.xrFrame(322, { tracked: true, viewCount: 1, drawnViews: 1, submitted: true,
        viewports: [{ width: 1080, height: 1920 }] });
    diagnostics.stop('WebSocket closed (1006)', 400);
    benchmark.stop(400);
    const lifetime = diagnostics.report(450);
    const sampled = benchmark.report(450);
    assert.equal(sampled.elapsedMs, 0);
    assert.equal(sampled.decodedPackets, 0);
    assert.equal(sampled.submittedFrames, 0);
    assert.equal(sampled.completedFrames, 0);
    assert.equal(sampled.webxr.callbacks, 0);
    assert.equal(lifetime.elapsedMs, 300);
    assert.equal(lifetime.exportedAtMs, 350);
    assert.equal(lifetime.packets.receivedRaw.count, 1);
    assert.equal(lifetime.packets.decodeCompleted.count, 1);
    assert.equal(lifetime.packets.ackSent.count, 1);
    assert.equal(lifetime.webxr.callbacks, 1);
    assert.equal(lifetime.webxr.submissions, 1);
    assert.equal(lifetime.webxr.boidFrames, 1);
    assert.deepEqual(lifetime.timeline.find(entry => entry.event === 'first-ack-sent'),
        { event: 'first-ack-sent', timeMs: 209, sequence: 0 });
});

test('first stop and failure stay fixed while later socket-close and cleanup evidence remain available', () => {
    const diagnostics = new SessionDiagnostics(100);
    diagnostics.failure('webgpu-device-lost', 'device lost', 120);
    diagnostics.failure('webxr', 'later XR rejection', 125);
    diagnostics.stop('device lost', 130);
    network(diagnostics, 'client-close', 131, { reason: 'device lost' });
    network(diagnostics, 'socket-error', 140, {}, { phase: 'closed', socketReadyState: 3 });
    network(diagnostics, 'socket-close', 150, { code: 1006, reason: '', wasClean: false },
        { phase: 'closed', socketReadyState: 3 });
    diagnostics.stop('WebSocket closed (1006)', 150);
    diagnostics.failure('transport', 'later transport observation', 151);
    diagnostics.cleanupFailed('end rejected', 160);
    diagnostics.cleanupFailed('later cleanup', 170);
    network(diagnostics, 'socket-close', 180, { code: 1000, reason: 'later duplicate', wasClean: true },
        { phase: 'closed', socketReadyState: 3 });
    const report = diagnostics.report(200);
    assert.deepEqual(report.firstFailure, { source: 'webgpu-device-lost', reason: 'device lost', timeMs: 20 });
    assert.deepEqual(report.stop, { reason: 'device lost', timeMs: 30 });
    assert.equal(report.elapsedMs, 30);
    assert.equal(report.exportedAtMs, 100);
    assert.equal(report.transport.clientClose.reason, 'device lost');
    assert.equal(report.transport.socketErrorAtMs, 40);
    assert.deepEqual([report.transport.socketClose.code, report.transport.socketClose.reason,
        report.transport.socketClose.wasClean, report.transport.socketClose.timeMs], [1006, '', false, 50]);
    assert.deepEqual(report.cleanupFailure, { reason: 'end rejected', timeMs: 60 });
    assert.equal(report.timeline.filter(entry => entry.event === 'session-stopped').length, 1);
    assert.equal(report.timeline.filter(entry => entry.event === 'socket-close').length, 1);
});

test('reports and incoming state snapshots cannot mutate retained evidence', () => {
    const diagnostics = new SessionDiagnostics(100);
    const input = { type: 'assignment', time: 110, state: state(), cameraIndex: 0, slotCapacity: 257, expectedClients: 1 };
    diagnostics.network(input);
    completePacket(diagnostics, 0, 120);
    diagnostics.decodeStarted(1, 140);
    submitFrame(diagnostics, 150);
    diagnostics.xrVisibility('visible');
    diagnostics.failure('test', 'first failure', 160);
    diagnostics.stop('first failure', 170);
    network(diagnostics, 'client-close', 171, { reason: 'first failure' });
    network(diagnostics, 'socket-close', 180, { code: 1006, reason: '', wasClean: false });
    diagnostics.cleanupFailed('cleanup failure', 190);
    const expected = diagnostics.report(200);
    const copy = diagnostics.report(200);
    input.state.phase = 'closed';
    input.cameraIndex = 9;
    copy.timeline[0].timeMs = 99;
    copy.timeline.push({ event: 'fake event', timeMs: 99 });
    copy.assignment.cameraIndex = 9;
    copy.firstFailure.reason = 'mutated';
    copy.cleanupFailure.reason = 'mutated';
    copy.stop.reason = 'mutated';
    copy.transport.latestState.queuedPackets = 99;
    copy.transport.clientClose.state.processingSequence = 99;
    copy.transport.socketClose.state.socketBufferedBytes = 99;
    copy.transport.clientClose.reason = 'mutated';
    copy.transport.socketClose.reason = 'mutated';
    copy.packets.receivedRaw.count = 99;
    copy.packets.ackSent.lastSequence = 99;
    copy.packets.decodeInFlight.sequence = 99;
    copy.packets.decodeCallbackMs.mean = 99;
    copy.webxr.callbacks = 99;
    assert.deepEqual(diagnostics.report(200), expected);
});

test('many packets and XR frames retain first milestones and fixed-size progress counters', () => {
    const diagnostics = new SessionDiagnostics(0);
    completePacket(diagnostics, 0, 10);
    submitFrame(diagnostics, 20);
    network(diagnostics, 'pose-sent', 23);
    const first = diagnostics.report(24);
    const packetCount = 3000;
    for (let sequence = 1; sequence < packetCount; ++sequence) {
        const time = 30 + sequence * 20;
        completePacket(diagnostics, sequence, time);
        submitFrame(diagnostics, time + 10);
        network(diagnostics, 'pose-sent', time + 13);
    }
    const report = diagnostics.report(100000);
    assert.deepEqual(report.timeline, first.timeline);
    assert.equal(report.packets.receivedRaw.count, packetCount);
    assert.equal(report.packets.ackSent.count, packetCount);
    assert.equal(report.packets.receivedApplicationBytes, packetCount * 92);
    assert.equal(report.packets.posesSent, packetCount);
    assert.equal(report.webxr.callbacks, packetCount);
    assert.equal(report.webxr.boidFrames, packetCount);
    assert.equal(report.packets.ackSent.firstSequence, 0);
    assert.equal(report.packets.ackSent.lastSequence, packetCount - 1);
    assert.equal(report.packets.decodeCallbackMs.count, packetCount);
    assert.equal(report.packets.decodeCallbackMs.mean, 4);
    assert.equal(report.packets.decodeCallbackMs.max, 4);
    assert.deepEqual(Object.keys(report.packets.receivedRaw).sort(),
        ['count', 'firstSequence', 'firstTimeMs', 'lastSequence', 'lastTimeMs']);
    assert.equal(Object.values(report.packets).some(Array.isArray), false);
    assert.equal(Object.values(report.webxr).some(Array.isArray), false);
});

test('receive, parse, decode, complete application callback and ACK have distinct progress', () => {
    const diagnostics = new SessionDiagnostics(100);
    network(diagnostics, 'simulation-received', 110, { rawSequence: 0, byteLength: 92 });
    network(diagnostics, 'packet-parsed', 111, { sequence: 0 });
    network(diagnostics, 'packet-callback-started', 112, { sequence: 0 });
    diagnostics.decodeStarted(0, 113);
    network(diagnostics, 'simulation-received', 115, { rawSequence: 1, byteLength: 104 });
    diagnostics.decodeCompleted(0, 123);
    let report = diagnostics.report(125);
    assert.equal(report.packets.receivedRaw.count, 2);
    assert.equal(report.packets.receivedApplicationBytes, 196);
    assert.equal(report.packets.parsed.count, 1);
    assert.equal(report.packets.callbackStarted.count, 1);
    assert.equal(report.packets.decodeStarted.count, 1);
    assert.equal(report.packets.decodeCompleted.count, 1);
    assert.equal(report.packets.callbackCompleted.count, 0);
    assert.equal(report.packets.ackSent.count, 0);
    assert.equal(report.packets.decodeInFlight, null);
    assert.deepEqual(report.packets.decodeCallbackMs, { count: 1, mean: 10, max: 10 });
    network(diagnostics, 'packet-callback-completed', 140, { sequence: 0 });
    network(diagnostics, 'ack-sent', 141, { sequence: 0 });
    report = diagnostics.report(142);
    assert.equal(report.packets.callbackCompleted.count, 1);
    assert.equal(report.packets.ackSent.count, 1);
    assert.equal(report.packets.ackSent.lastTimeMs, 41);
    assert.equal(report.packets.receivedRaw.lastSequence, 1);
    assert.equal(report.packets.parsed.lastSequence, 0);
});

test('queue high-water mark includes actual enqueue but not the rejected candidate', () => {
    const diagnostics = new SessionDiagnostics(0);
    network(diagnostics, 'packet-queued', 1, {}, { queuedPackets: 1 });
    network(diagnostics, 'packet-callback-started', 2, { sequence: 0 },
        { processingPacket: true, processingSequence: 0 });
    for (let queued = 1; queued <= 3; ++queued) {
        network(diagnostics, 'packet-queued', 2 + queued, {},
            { queuedPackets: queued, processingPacket: true, processingSequence: 0 });
    }
    network(diagnostics, 'simulation-received', 6, { rawSequence: 4, byteLength: 92 },
        { queuedPackets: 3, processingPacket: true, processingSequence: 0, socketBufferedBytes: 40 });
    network(diagnostics, 'client-close', 7, { reason: 'Client pending packet limit reached' },
        { queuedPackets: 3, processingPacket: true, processingSequence: 0, socketBufferedBytes: 40 });
    diagnostics.stop('Client pending packet limit reached', 7);
    network(diagnostics, 'socket-close', 8, { code: 1000, reason: '', wasClean: true },
        { phase: 'closed', socketReadyState: 3 });
    const report = diagnostics.report(10);
    assert.equal(report.transport.maxPendingPackets, 4);
    assert.equal(report.transport.maxSocketBufferedBytes, 40);
    assert.equal(report.transport.clientClose.state.queuedPackets, 3);
    assert.equal(report.transport.clientClose.state.processingSequence, 0);
    assert.equal(report.transport.latestState.queuedPackets, 0);
});

test('decode pending at first stop remains visible and late completion cannot rewrite session counts', () => {
    const diagnostics = new SessionDiagnostics(100);
    network(diagnostics, 'packet-callback-started', 110, { sequence: 4 });
    diagnostics.decodeStarted(4, 111);
    diagnostics.stop('WebSocket closed (1006)', 120);
    diagnostics.decodeCompleted(4, 130);
    network(diagnostics, 'packet-callback-completed', 131, { sequence: 4 });
    network(diagnostics, 'ack-sent', 132, { sequence: 4 });
    network(diagnostics, 'pose-sent', 133);
    submitFrame(diagnostics, 140);
    diagnostics.xrVisibility('hidden');
    const report = diagnostics.report(200);
    assert.deepEqual(report.packets.decodeInFlight, { sequence: 4, timeMs: 11 });
    assert.equal(report.packets.decodeStarted.count, 1);
    assert.equal(report.packets.decodeCompleted.count, 0);
    assert.equal(report.packets.callbackCompleted.count, 0);
    assert.equal(report.packets.ackSent.count, 0);
    assert.equal(report.packets.posesSent, 0);
    assert.deepEqual(report.packets.decodeCallbackMs, { count: 0, mean: null, max: null });
    assert.equal(report.webxr.callbacks, 0);
    assert.equal(report.webxr.visibilityState, null);
    assert.equal(report.elapsedMs, 20);
});

test('XR callback and tracked pose can be recorded before a frame fails without a submission', () => {
    const diagnostics = new SessionDiagnostics(100);
    diagnostics.xrEvent({ type: 'callback-entered', time: 110 });
    diagnostics.xrEvent({ type: 'tracked-pose', time: 112 });
    diagnostics.failure('webxr', 'pose send failed', 113);
    diagnostics.stop('WebXR: pose send failed', 114);
    const report = diagnostics.report(120);
    assert.equal(report.webxr.callbacks, 1);
    assert.equal(report.webxr.trackedCallbacks, 1);
    assert.equal(report.webxr.submissions, 0);
    assert.equal(report.webxr.boidFrames, 0);
    assert.equal(report.timeline.some(entry => entry.event === 'first-tracked-pose'), true);
    assert.equal(report.timeline.some(entry => entry.event === 'first-xr-submission'), false);
});

test('untracked, clear-only and boid submissions remain separate with visibility transition counts', () => {
    const diagnostics = new SessionDiagnostics(0);
    diagnostics.xrVisibility('visible');
    diagnostics.xrVisibility('visible');
    diagnostics.xrVisibility('visible-blurred');
    diagnostics.xrVisibility('hidden');
    diagnostics.xrVisibility('visible');
    diagnostics.xrEvent({ type: 'callback-entered', time: 10 });
    diagnostics.xrEvent({ type: 'untracked-pose', time: 11 });
    submitFrame(diagnostics, 20, 0, 1);
    submitFrame(diagnostics, 30, 2, 2);
    const report = diagnostics.report(40);
    assert.equal(report.webxr.callbacks, 3);
    assert.equal(report.webxr.untrackedCallbacks, 1);
    assert.equal(report.webxr.trackedCallbacks, 2);
    assert.equal(report.webxr.submissions, 2);
    assert.equal(report.webxr.clearOnlySubmissions, 1);
    assert.equal(report.webxr.boidFrames, 1);
    assert.equal(report.webxr.drawnViews, 2);
    assert.equal(report.webxr.lastViewCount, 2);
    assert.equal(report.webxr.visibilityChanges, 3);
    assert.equal(report.webxr.visibilityState, 'visible');
});
