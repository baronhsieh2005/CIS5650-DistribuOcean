import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { receiveNetworkMessage } = require(resolve('.packet-wire-test/client/packetWire.js'));
const { setNetworkPacketCallback } = require(resolve('.packet-wire-test/client/cudaPacket.js'));
const slotCapacity = 20_000;

function fixture(name = 'packet.bin') {
    const bytes = readFileSync(resolve('.packet-wire-test', name));
    return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function decode(message, capacity = slotCapacity) {
    let packet;
    setNetworkPacketCallback(value => { packet = value; });
    receiveNetworkMessage(message, capacity);
    assert.ok(packet);
    return packet;
}

test('C++ binary message reconstructs the existing packet interface', () => {
    const message = fixture();
    assert.equal(message.byteLength, 110);
    const packet = decode(message);
    assert.deepEqual(packet.update.header, { sequence: 0x01020304, byteLength: 6 });
    assert.equal(packet.newBoids.header.sequence, 0x01020304);
    assert.equal(packet.newBoids.header.byteLength, 12);
    assert.deepEqual(packet.newBoids.header.camera.position, [1.25, -2.5, 3.75]);
    assert.equal(packet.newBoids.header.camera.maxDepth, 936);
    assert.deepEqual(Array.from(packet.newBoids.header.camera.inverseProjView),
        Array.from({ length: 16 }, (_, i) => i + 1));
    assert.deepEqual(Array.from(packet.update.bytes), [0x00, 0x04, 0x00, 0xfe, 0x00, 0x01]);
    assert.deepEqual(Array.from(packet.newBoids.bytes),
        [0x00, 0x00, 0x80, 0x40, 0x34, 0x12, 0x01, 0x80, 0x55, 0xaa, 0x78, 0x56]);
    assert.equal(packet.update.bytes.buffer, message);
    assert.equal(packet.newBoids.bytes.buffer, message);
    assert.equal(packet.newBoids.bytes.byteOffset, 98);
});

test('empty payloads remain valid', () => {
    const packet = decode(fixture('empty.bin'));
    assert.equal(packet.update.header.sequence, 0);
    assert.equal(packet.update.bytes.byteLength, 0);
    assert.equal(packet.newBoids.bytes.byteLength, 0);
});

test('maximum-sized payloads remain valid at the framing layer', () => {
    const packet = decode(fixture('maximum.bin'));
    assert.equal(packet.update.bytes.byteLength, slotCapacity * 6);
    assert.equal(packet.newBoids.bytes.byteLength, slotCapacity * 6);
});

test('short, truncated, and oversized messages are rejected', () => {
    const message = fixture();
    assert.throws(() => decode(message.slice(0, 91)), RangeError);
    assert.throws(() => decode(message.slice(0, 109)), RangeError);
    const extra = new Uint8Array(message.byteLength + 1);
    extra.set(new Uint8Array(message));
    assert.throws(() => decode(extra.buffer), RangeError);
});

test('record lengths and configured capacity are enforced', () => {
    const message = fixture();
    new DataView(message).setUint32(4, 5, true);
    assert.throws(() => decode(message), RangeError);
    const badNewLength = fixture();
    new DataView(badNewLength).setUint32(8, 7, true);
    assert.throws(() => decode(badNewLength), RangeError);
    assert.throws(() => decode(fixture(), 1), RangeError);
    assert.throws(() => decode(fixture(), 0), RangeError);
    assert.throws(() => decode(fixture(), 32768), RangeError);
    assert.throws(() => decode(fixture(), 2.5), RangeError);
});

test('non-finite camera metadata and non-positive depth are rejected', () => {
    for (const [offset, value] of [[12, Infinity], [24, NaN], [88, 0], [88, NaN]]) {
        const message = fixture();
        new DataView(message).setFloat32(offset, value, true);
        assert.throws(() => decode(message), RangeError);
    }
});

test('invalid messages do not reach the existing callback', () => {
    let calls = 0;
    setNetworkPacketCallback(() => { calls++; });
    assert.throws(() => receiveNetworkMessage(fixture().slice(0, 93), slotCapacity), RangeError);
    assert.equal(calls, 0);
});
