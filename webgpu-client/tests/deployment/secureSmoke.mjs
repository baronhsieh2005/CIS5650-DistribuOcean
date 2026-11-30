import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { randomBytes } from 'node:crypto';
import { request } from 'node:https';
import { resolve } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';

const require = createRequire(import.meta.url);
const { NetworkClient } = require(resolve('.deployment-test/client/network/networkClient.js'));
const { defaultNetworkUrl } = require(resolve('.deployment-test/client/network/networkUrl.js'));

if (!process.argv[2]) throw new Error('Usage: node secureSmoke.mjs <https-origin> [expected-clients] [packet-count]');
if (process.env.NODE_TLS_REJECT_UNAUTHORIZED === '0') throw new Error('TLS verification must remain enabled');
const page = new URL(process.argv[2]);
const count = Number(process.argv[3] ?? '2');
const target = Number(process.argv[4] ?? '20');
if (page.protocol !== 'https:' || page.username || page.password || page.pathname !== '/' || page.search || page.hash ||
    !Number.isInteger(count) || count < 1 || !Number.isInteger(target) || target < 1) {
    throw new RangeError('Usage: node secureSmoke.mjs <https-origin> [expected-clients] [packet-count]');
}
const endpoint = defaultNetworkUrl(page);

async function checkPage(path) {
    const pageUrl = new URL(path, page);
    const response = await fetch(pageUrl, { redirect: 'error', signal: AbortSignal.timeout(10000) });
    assert.equal(response.status, 200);
    assert.match(response.headers.get('content-type') ?? '', /text\/html/i);
    const html = await response.text();
    const scripts = [...html.matchAll(/<script\b[^>]*\bsrc=["']([^"']+)["'][^>]*>/gi)];
    assert.ok(scripts.length > 0, `No compiled scripts in ${path}`);
    for (const [, src] of scripts) {
        const asset = new URL(src, pageUrl);
        assert.equal(asset.origin, page.origin);
        assert.ok(asset.pathname.startsWith('/assets/'), `Unbuilt script in ${path}: ${src}`);
        const result = await fetch(asset, { redirect: 'error', signal: AbortSignal.timeout(10000) });
        assert.equal(result.status, 200);
        assert.match(result.headers.get('content-type') ?? '', /javascript/i);
        assert.ok((await result.arrayBuffer()).byteLength > 0);
    }
    console.log(`HTTPS page and entry assets: ${path}`);
}

function checkRejectedUpgrade(origin) {
    return new Promise((resolve, reject) => {
        const headers = {
            Connection: 'Upgrade',
            Upgrade: 'websocket',
            'Sec-WebSocket-Version': '13',
            'Sec-WebSocket-Key': randomBytes(16).toString('base64'),
        };
        if (origin) headers.Origin = origin;
        const req = request(new URL('/ws', page), { headers, timeout: 10000 }, response => {
            response.resume();
            if (response.statusCode === 403) resolve();
            else reject(new Error(`Expected rejected upgrade (403), got ${response.statusCode}`));
        });
        req.on('upgrade', (_, socket) => {
            socket.destroy();
            reject(new Error('Unexpectedly accepted an invalid Origin'));
        });
        req.on('timeout', () => req.destroy(new Error('Upgrade rejection timed out')));
        req.on('error', reject);
        req.end();
    });
}

async function waitFor(condition, description, timeout = 10000) {
    const deadline = Date.now() + timeout;
    while (Date.now() < deadline) {
        if (condition()) return;
        await delay(10);
    }
    throw new Error(`Timed out waiting for ${description}`);
}

await checkPage('/');
await checkPage('/network/index.html');
const ordinary = await fetch(new URL('/ws', page), { signal: AbortSignal.timeout(10000) });
assert.equal(ordinary.status, 403);
await ordinary.arrayBuffer();
await checkRejectedUpgrade('https://invalid.example');
await checkRejectedUpgrade(undefined);
console.log('Non-WebSocket and invalid-Origin requests rejected');

const NativeWebSocket = globalThis.WebSocket;
globalThis.WebSocket = class extends NativeWebSocket {
    constructor(url) {
        super(url, { headers: { Origin: page.origin } });
    }
};

let releaseReady;
const readiness = new Promise(resolve => { releaseReady = resolve; });
const clients = [];
try {
    for (let i = 0; i < count; ++i) {
        const participant = { assignment: undefined, started: false, received: 0, bytes: 0, closed: undefined };
        participant.client = new NetworkClient(endpoint, {
            onAssignment: async assignment => {
                participant.assignment = assignment;
                if (i === count - 1) await readiness;
            },
            onStarted: () => { participant.started = true; },
            onPacket: async packet => {
                assert.equal(packet.update.header.sequence, participant.received);
                ++participant.received;
                participant.bytes += packet.update.bytes.byteLength + packet.newBoids.bytes.byteLength;
            },
            onClosed: reason => { participant.closed = reason; },
        });
        clients.push(participant);
    }
    const checkClosed = () => {
        const closed = clients.find(client => client.closed);
        if (closed) throw new Error(`Unexpected session closure: ${closed.closed}`);
    };
    await waitFor(() => { checkClosed(); return clients.every(client => client.assignment); }, 'assignments');
    assert.deepEqual(clients.map(client => client.assignment.cameraIndex).sort((a, b) => a - b),
        Array.from({ length: count }, (_, i) => i));
    assert.ok(clients.every(client => client.assignment.expectedClients === count));
    await delay(200);
    checkClosed();
    assert.ok(clients.every(client => !client.started && client.received === 0));
    releaseReady();
    await waitFor(() => { checkClosed(); return clients.every(client => client.started && client.received >= target); },
        `${target} packets per client`, 120000);
    for (const client of clients) {
        console.log(`Camera ${client.assignment.cameraIndex}: ${client.received} consecutive packets, ${client.bytes} record bytes`);
    }
    console.log('Secure deployment smoke test passed (CPU consumers)');
} finally {
    releaseReady();
    for (const client of clients) client.client.close();
    globalThis.WebSocket = NativeWebSocket;
}
