import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { test } from 'node:test';

const require = createRequire(import.meta.url);
const { defaultNetworkUrl } = require(resolve('.deployment-test/client/network/networkUrl.js'));

test('HTTPS uses the same authority and secure WebSocket path', () => {
    assert.equal(defaultNetworkUrl(new URL('https://192.0.2.10:8443/network/index.html')), 'wss://192.0.2.10:8443/ws');
    assert.equal(defaultNetworkUrl(new URL('https://demo.example.org/network/')), 'wss://demo.example.org/ws');
    assert.equal(defaultNetworkUrl(new URL('https://[2001:db8::1]:8443/network/')), 'wss://[2001:db8::1]:8443/ws');
});

test('local HTTP development keeps the N6 endpoint', () => {
    for (const host of ['localhost', '127.0.0.1', '[::1]']) {
        assert.equal(defaultNetworkUrl(new URL(`http://${host}:5173/network/`)), 'ws://127.0.0.1:8765');
    }
});

test('nonlocal cleartext and other schemes do not default to a socket', () => {
    assert.equal(defaultNetworkUrl(new URL('http://192.0.2.10:5173/network/')), '');
    assert.equal(defaultNetworkUrl(new URL('http://demo.example.org/network/')), '');
    assert.equal(defaultNetworkUrl(new URL('file:///network/index.html')), '');
});
