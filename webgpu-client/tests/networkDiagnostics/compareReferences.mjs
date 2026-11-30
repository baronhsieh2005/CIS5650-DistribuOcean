import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

function check(condition, message) {
    if (!condition) throw new Error(message);
}

function validate(reference, host) {
    check(reference?.version === 1 && Number.isInteger(reference.cameraIndex) && reference.cameraIndex >= 0 &&
        Number.isInteger(reference.sequence) && reference.sequence >= 0 && reference.sequence < 0xffffffff &&
        Number.isInteger(reference.slotCapacity) && reference.slotCapacity > 0 && reference.slotCapacity <= 0x7fff,
    'Invalid reference metadata');
    check(typeof reference.wireHex === 'string' && reference.wireHex.length % 2 === 0 && !/[^0-9a-f]/.test(reference.wireHex), 'Invalid wire bytes');
    const wire = Buffer.from(reference.wireHex, 'hex');
    check(wire.length >= 92 && wire.readUInt32LE(0) === reference.sequence, 'Invalid wire sequence');
    const updateLength = wire.readUInt32LE(4), newLength = wire.readUInt32LE(8);
    check(updateLength % 6 === 0 && newLength % 6 === 0 && updateLength <= reference.slotCapacity * 6 &&
        newLength <= reference.slotCapacity * 6 && wire.length === 92 + updateLength + newLength, 'Invalid wire length');
    check(Array.isArray(reference.projection) && reference.projection.length === 16 && reference.projection.every(Number.isFinite), 'Invalid projection');
    check(Array.isArray(reference.rows), 'Invalid rows');
    const rows = new Map();
    const ids = new Set();
    for (const row of reference.rows) {
        check(Array.isArray(row) && row.length === (host ? 8 : 4) && row.every(Number.isFinite) &&
            Number.isInteger(row[0]) && row[0] >= 0 && row[0] < reference.slotCapacity && !rows.has(row[0]), 'Invalid or duplicate slot');
        if (host) {
            check(Number.isInteger(row[1]) && row[1] >= 0 && !ids.has(row[1]), 'Invalid or duplicate host boid ID');
            ids.add(row[1]);
        }
        rows.set(row[0], row);
    }
    return rows;
}

function summary(values) {
    if (!values.length) return { count: 0, mean: null, rms: null, p95: null, max: null };
    const sorted = [...values].sort((a, b) => a - b);
    return { count: values.length, mean: values.reduce((a, b) => a + b, 0) / values.length,
        rms: Math.sqrt(values.reduce((a, b) => a + b * b, 0) / values.length),
        p95: sorted[Math.ceil(sorted.length * 0.95) - 1], max: sorted.at(-1) };
}

function distance(a, b) { return Math.hypot(...a.map((value, i) => value - b[i])); }

function project(matrix, point, openGL) {
    const p = [...point, 1];
    const clip = Array.from({ length: 4 }, (_, row) => p.reduce((value, v, column) => value + matrix[column * 4 + row] * v, 0));
    if (clip[3] <= 0 || !clip.every(Number.isFinite)) return undefined;
    const ndc = clip.slice(0, 3).map(value => value / clip[3]);
    if (openGL) ndc[2] = (ndc[2] + 1) / 2;
    return ndc.every(Number.isFinite) ? ndc : undefined;
}

function inside(p) { return !!p && Math.abs(p[0]) <= 1 && Math.abs(p[1]) <= 1 && p[2] >= 0 && p[2] <= 1; }

export function compareReferences(host, client) {
    const expected = validate(host, true), decoded = validate(client, false);
    for (const key of ['cameraIndex', 'sequence', 'slotCapacity', 'wireHex']) {
        check(host[key] === client[key], `Reference mismatch: ${key}`);
    }
    const missing = [...expected.keys()].filter(slot => !decoded.has(slot));
    const unexpected = [...decoded.keys()].filter(slot => !expected.has(slot));
    const compression = [], decoder = [], total = [], cameraNdc = [], combinedNdc = [];
    let clipDisagreements = 0, cameraClipDisagreements = 0;
    const hostPoints = [], clientPoints = [];
    for (const [slot, row] of expected) {
        const truth = row.slice(2, 5), estimate = row.slice(5, 8);
        compression.push(distance(truth, estimate));
        if (!decoded.has(slot)) continue;
        const actual = decoded.get(slot).slice(1);
        decoder.push(distance(estimate, actual));
        total.push(distance(truth, actual));
        const hostNdc = project(host.projection, estimate, true);
        const cameraOnly = project(client.projection, estimate, false);
        const clientNdc = project(client.projection, actual, false);
        if (inside(hostNdc) !== inside(cameraOnly)) ++cameraClipDisagreements;
        if (inside(hostNdc) !== inside(clientNdc)) ++clipDisagreements;
        if (inside(hostNdc) && inside(cameraOnly)) cameraNdc.push(distance(hostNdc.slice(0, 2), cameraOnly.slice(0, 2)));
        if (inside(hostNdc) && inside(clientNdc)) combinedNdc.push(distance(hostNdc.slice(0, 2), clientNdc.slice(0, 2)));
    }
    for (const row of expected.values()) {
        const ndc = project(host.projection, row.slice(5, 8), true);
        if (inside(ndc)) hostPoints.push(ndc);
    }
    for (const row of decoded.values()) {
        const ndc = project(client.projection, row.slice(1), false);
        if (inside(ndc)) clientPoints.push(ndc);
    }
    return { report: { cameraIndex: host.cameraIndex, sequence: host.sequence, slotCapacity: host.slotCapacity,
        wireBytes: host.wireHex.length / 2, exactWireMatch: true, hostActive: expected.size, clientActive: decoded.size,
        matched: decoder.length, missing, unexpected, activeSlotsMatch: missing.length === 0 && unexpected.length === 0,
        compressionWorldUnits: summary(compression), decoderWorldUnits: summary(decoder), totalWorldUnits: summary(total),
        cameraOnlyNdcXY: summary(cameraNdc), combinedNdcXY: summary(combinedNdc), cameraClipDisagreements, clipDisagreements,
        hostVisibleCenters: hostPoints.length, clientVisibleCenters: clientPoints.length }, hostPoints, clientPoints };
}

export function comparisonSvg(hostPoints, clientPoints) {
    const width = 640, height = 360;
    const panel = (points, offset, color) => points.map(p => `<circle cx="${(offset + (p[0] + 1) * width / 2).toFixed(2)}" cy="${(36 + (1 - p[1]) * height / 2).toFixed(2)}" r="1.1" fill="${color}"/>`).join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1304 404"><rect width="1304" height="404" fill="#0b1220"/><g fill="white" font-family="sans-serif" font-size="16"><text x="8" y="24">CUDA host estimate · original GL projection</text><text x="656" y="24">GPU decoded state · actual WebGPU uniform</text></g><g opacity=".8">${panel(hostPoints, 4, '#7dd3fc')}${panel(clientPoints, 656, '#86efac')}</g></svg>`;
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    try {
        const [hostPath, clientPath, reportPath, svgPath] = process.argv.slice(2);
        check(hostPath && clientPath && reportPath && svgPath, 'Usage: node compareReferences.mjs host.json client.json report.json comparison.svg');
        const host = JSON.parse(readFileSync(hostPath, 'utf8')), client = JSON.parse(readFileSync(clientPath, 'utf8'));
        const result = compareReferences(host, client);
        writeFileSync(reportPath, JSON.stringify(result.report, null, 2) + '\n');
        writeFileSync(svgPath, comparisonSvg(result.hostPoints, result.clientPoints));
        console.log(JSON.stringify(result.report, null, 2));
        if (!result.report.activeSlotsMatch) process.exitCode = 1;
    } catch (error) {
        console.error(error.message);
        process.exitCode = 1;
    }
}
