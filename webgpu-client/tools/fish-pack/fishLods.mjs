import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';
import { boundsOf, digest, floatsPerVertex, requireCondition } from './fishSource.mjs';

export const meshoptimizerVersion = '1.3.0';
const normalPolicy = 'first source unit normal at each exact position/color; unlit only, not lighting-equivalent';

export function dataHashes(vertices, indices) {
    const vertexBytes = Buffer.alloc(vertices.byteLength);
    const indexBytes = Buffer.alloc(indices.byteLength);
    vertices.forEach((value, index) => vertexBytes.writeFloatLE(value, index * 4));
    indices.forEach((value, index) => indexBytes.writeUInt16LE(value, index * 2));
    return { vertexFloat32LE: digest(vertexBytes), indexUint16LE: digest(indexBytes) };
}

export function weldUnlitFish(vertices, indices) {
    const words = new Uint32Array(vertices.buffer, vertices.byteOffset, vertices.length);
    const unique = new Map();
    const remap = new Uint32Array(vertices.length / floatsPerVertex);
    const result = [];
    for (let vertex = 0; vertex < remap.length; ++vertex) {
        const offset = vertex * floatsPerVertex;
        const key = [0, 1, 2, 6, 7, 8].map(component => words[offset + component]).join(',');
        let index = unique.get(key);
        if (index === undefined) {
            index = unique.size;
            unique.set(key, index);
            result.push(...vertices.subarray(offset, offset + floatsPerVertex));
        }
        remap[vertex] = index;
    }
    requireCondition(indices.every(index => index < remap.length), 'Fish source index is out of range');
    return { vertices: new Float32Array(result), indices: Uint32Array.from(indices, index => remap[index]) };
}

function materialIndex(vertices, vertex, parts) {
    return parts.findIndex(part => part.linearColor.every((value, channel) =>
        Math.fround(value) === vertices[vertex * floatsPerVertex + 6 + channel]));
}

function triangleArea(vertices, indices, at) {
    const a = indices[at] * floatsPerVertex;
    const b = indices[at + 1] * floatsPerVertex;
    const c = indices[at + 2] * floatsPerVertex;
    const ab = [0, 1, 2].map(axis => vertices[b + axis] - vertices[a + axis]);
    const ac = [0, 1, 2].map(axis => vertices[c + axis] - vertices[a + axis]);
    return Math.hypot(ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
        ab[0] * ac[1] - ab[1] * ac[0]);
}

function compactByMaterial(vertices, indices, sourceParts, optimize) {
    const groups = sourceParts.map(() => []);
    for (let at = 0; at < indices.length; at += 3) {
        const part = materialIndex(vertices, indices[at], sourceParts);
        requireCondition(part >= 0 && [1, 2].every(corner =>
            materialIndex(vertices, indices[at + corner], sourceParts) === part),
        'Simplification changed the original constant-color triangle palette');
        groups[part].push(indices[at], indices[at + 1], indices[at + 2]);
    }
    const packed = [];
    const packedIndices = [];
    const materialParts = [];
    for (let part = 0; part < groups.length; ++part) {
        requireCondition(groups[part].length > 0, 'Simplification removed a complete fish color part');
        const localIndices = new Uint32Array(groups[part]);
        const [remap, count] = optimize ? MeshoptEncoder.reorderMesh(localIndices, true, false) :
            MeshoptSimplifier.compactMesh(localIndices);
        const localVertices = new Float32Array(count * floatsPerVertex);
        for (let old = 0; old < remap.length; ++old) {
            if (remap[old] !== 0xffffffff) localVertices.set(vertices.subarray(old * floatsPerVertex,
                (old + 1) * floatsPerVertex), remap[old] * floatsPerVertex);
        }
        const vertexOffset = packed.length / floatsPerVertex;
        materialParts.push({ ...sourceParts[part], vertexOffset, vertexCount: count,
            firstIndex: packedIndices.length, indexCount: localIndices.length, triangleCount: localIndices.length / 3 });
        packed.push(...localVertices);
        packedIndices.push(...localIndices.map(index => index + vertexOffset));
    }
    requireCondition(packed.length / floatsPerVertex < 65536, 'Prepared fish exceeds uint16 index range');
    return { vertices: new Float32Array(packed), indices: new Uint16Array(packedIndices), materialParts };
}

export function prepareProtection(reference, welded) {
    const { vertices, indices } = welded;
    const count = vertices.length / floatsPerVertex;
    const incident = Array.from({ length: count }, () => []);
    for (let at = 0; at < indices.length; at += 3) {
        for (let corner = 0; corner < 3; ++corner) incident[indices[at + corner]].push(at);
    }
    const protectedTriangles = new Set();
    const largestFace = offsets => offsets.reduce((best, at) =>
        triangleArea(vertices, indices, at) > triangleArea(vertices, indices, best) ? at : best);
    for (let vertex = 0; vertex < count; ++vertex) {
        if ([0, 1, 2].some(axis => vertices[vertex * floatsPerVertex + axis] === reference.info.bounds.min[axis] ||
            vertices[vertex * floatsPerVertex + axis] === reference.info.bounds.max[axis])) {
            protectedTriangles.add(largestFace(incident[vertex]) / 3);
        }
    }

    // Disconnected same-color fins/stripes each retain a complete source face.
    const visited = new Uint8Array(indices.length / 3);
    const components = [];
    for (let start = 0; start < indices.length; start += 3) {
        if (visited[start / 3]) continue;
        const stack = [start];
        const faces = [];
        visited[start / 3] = 1;
        while (stack.length) {
            const at = stack.pop();
            faces.push(at);
            for (let corner = 0; corner < 3; ++corner) {
                for (const neighbor of incident[indices[at + corner]]) {
                    if (!visited[neighbor / 3]) {
                        visited[neighbor / 3] = 1;
                        stack.push(neighbor);
                    }
                }
            }
        }
        const protectedTriangle = largestFace(faces) / 3;
        protectedTriangles.add(protectedTriangle);
        const material = materialIndex(vertices, indices[start], reference.info.materialParts);
        components.push({ material: reference.info.materialParts[material].name,
            sourceTriangleCount: faces.length, protectedSourceTriangle: protectedTriangle });
    }
    const locks = new Uint8Array(count);
    for (const triangle of protectedTriangles) {
        for (let corner = 0; corner < 3; ++corner) locks[indices[triangle * 3 + corner]] = 1;
    }
    return { locks, protectedTriangles: [...protectedTriangles].sort((a, b) => a - b), components };
}

function materialBoundaryLocks(vertices, sourceLocks, sourceParts, preserveMaterialParts) {
    const groups = new Map();
    for (let vertex = 0; vertex < vertices.length / floatsPerVertex; ++vertex) {
        const at = vertex * floatsPerVertex;
        const position = Array.from(vertices.subarray(at, at + 3)).join(',');
        const group = groups.get(position) ?? [];
        group.push(vertex);
        groups.set(position, group);
    }
    const locks = sourceLocks.slice();
    for (const group of groups.values()) {
        if (group.length > 1) group.forEach(vertex => { locks[vertex] = 1; });
        if (group.some(vertex => preserveMaterialParts.includes(
            sourceParts[materialIndex(vertices, vertex, sourceParts)].name))) {
            group.forEach(vertex => { locks[vertex] = 1; });
        }
    }
    return locks;
}

function validatePacked(packed, reference) {
    const { vertices, indices } = packed;
    requireCondition(vertices.every(Number.isFinite) && indices.length > 0 && indices.length % 3 === 0 &&
        indices.every(index => index < vertices.length / floatsPerVertex), 'Invalid prepared fish streams');
    requireCondition(new Set(indices).size === vertices.length / floatsPerVertex,
        'Prepared fish contains unreferenced vertex records');
    const bounds = boundsOf(vertices);
    requireCondition(['min', 'max'].every(side => bounds[side].every((value, axis) =>
        value === reference.info.bounds[side][axis])), 'Fish LOD lost a protected source extent');
    for (let at = 0; at < indices.length; at += 3) {
        requireCondition(triangleArea(vertices, indices, at) > 0, 'Prepared fish contains a degenerate triangle');
    }
    return bounds;
}

function orientedTriangleKey(vertices, indices, at) {
    const corners = [0, 1, 2].map(corner => [0, 1, 2, 6, 7, 8].map(component =>
        vertices[indices[at + corner] * floatsPerVertex + component]).join(','));
    return [0, 1, 2].map(start => [0, 1, 2].map(corner => corners[(start + corner) % 3]).join(';')).sort()[0];
}

function validateProtectedFaces(packed, reference, protectedTriangles) {
    const actual = new Set();
    for (let at = 0; at < packed.indices.length; at += 3) {
        actual.add(orientedTriangleKey(packed.vertices, packed.indices, at));
    }
    requireCondition(protectedTriangles.every(triangle => actual.has(
        orientedTriangleKey(reference.vertices, reference.indices, triangle * 3))),
    'Fish LOD lost a protected fin/stripe/extent face');
}

function makeAsset(reference, packed, level, preparation) {
    const bounds = validatePacked(packed, reference);
    return { info: { ...reference.info, id: `${reference.info.species}-${level}-v1`,
        vertexCount: packed.vertices.length / floatsPerVertex, indexCount: packed.indices.length,
        triangleCount: packed.indices.length / 3, bounds, materialParts: packed.materialParts,
        lod: { variant: 'fish-pack-lod-v1', level, sourceId: reference.info.id,
            sourceVertexCount: reference.info.vertexCount, sourceTriangleCount: reference.info.triangleCount,
            selection: 'fixed', normalPolicy, ...preparation } }, vertices: packed.vertices, indices: packed.indices };
}

export async function prepareFishLods(reference, settings, expectedWeldedCount) {
    await Promise.all([MeshoptSimplifier.ready, MeshoptEncoder.ready]);
    const welded = weldUnlitFish(reference.vertices, reference.indices);
    requireCondition(welded.vertices.length / floatsPerVertex === expectedWeldedCount,
        'Reviewed exact fish weld count differs');
    const protection = prepareProtection(reference, welded);
    const assets = { reference, welded: makeAsset(reference,
        compactByMaterial(welded.vertices, welded.indices, reference.info.materialParts, false), 'welded',
        { method: 'exact-position-color-weld', trianglesSimplified: false, cacheOptimized: false,
            targetTriangleCount: reference.info.triangleCount, measuredError: 0,
            errorMetric: 'exact triangle positions and colors' }) };
    const count = welded.vertices.length / floatsPerVertex;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    for (let vertex = 0; vertex < count; ++vertex) {
        positions.set(welded.vertices.subarray(vertex * floatsPerVertex, vertex * floatsPerVertex + 3), vertex * 3);
        colors.set(welded.vertices.subarray(vertex * floatsPerVertex + 6, vertex * floatsPerVertex + 9), vertex * 3);
    }
    for (const { level, targetTriangles, targetError, colorWeight, flags = ['Permissive'],
        lockMaterialBoundaries = false, preserveMaterialParts = [] } of settings) {
        requireCondition((lockMaterialBoundaries || preserveMaterialParts.length === 0) &&
            preserveMaterialParts.every(name => reference.info.materialParts.some(part => part.name === name)),
        'Whole material preservation requires boundary locks and reviewed part names');
        const protectedTriangles = new Set(protection.protectedTriangles);
        for (const part of reference.info.materialParts) {
            if (preserveMaterialParts.includes(part.name)) {
                for (let at = part.firstIndex; at < part.firstIndex + part.indexCount; at += 3) {
                    protectedTriangles.add(at / 3);
                }
            }
        }
        const protectedSourceTriangles = [...protectedTriangles].sort((a, b) => a - b);
        const attributeWeights = [colorWeight, colorWeight, colorWeight];
        const locks = lockMaterialBoundaries ? materialBoundaryLocks(welded.vertices, protection.locks,
            reference.info.materialParts, preserveMaterialParts) : protection.locks;
        const [indices, measuredError] = MeshoptSimplifier.simplifyWithAttributes(welded.indices,
            positions, 3, colors, 3, attributeWeights, locks, targetTriangles * 3, targetError, flags);
        requireCondition(indices.length < welded.indices.length && measuredError <= targetError,
            `${reference.info.species} ${level} simplification did not meet its error policy`);
        const packed = compactByMaterial(welded.vertices, indices, reference.info.materialParts, true);
        validateProtectedFaces(packed, reference, protectedSourceTriangles);
        assets[level] = makeAsset(reference, packed, level,
            { method: 'meshoptimizer-attribute-simplification', meshoptimizerVersion,
                trianglesSimplified: true, cacheOptimized: true, targetTriangleCount: targetTriangles,
                targetError, measuredError, errorMetric: 'normalized combined position and RGB approximation; not a pixel bound',
                attributeWeights, flags, lockMaterialBoundaries, preserveMaterialParts,
                lockedVertices: locks.reduce((sum, value) => sum + Number(value !== 0), 0),
                protectedSourceTriangles, sourceColorComponents: protection.components,
                positionsUpdated: false, colorsUpdated: false, outputPaletteValidated: true });
    }
    return { assets, protection };
}
