import { createHash } from 'node:crypto';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';
import { prepareDoryMesh } from '../prepareDoryMesh.mjs';

// Offline only. The browser imports the generated arrays, not meshoptimizer.
const meshoptimizerVersion = '1.3.0';
const sourceVertexHash = '4418b68f65a3135d0ef7f9f017cec2972af972051afafab25033aef813129b43';
const sourceIndexHash = '773a0eb28de639f26ef8a825c8fb4f9ae651b6ba451cad5de291e6ec62805f65';
const floatsPerVertex = 9;
const levels = [
    { level: 'medium', targetTriangles: 200, targetError: 0.016, colorWeight: 1 },
    { level: 'low', targetTriangles: 120, targetError: 0.03, colorWeight: 5 },
];
const normalPolicy = 'first source unit normal at each exact position/color; unlit only, not lighting-equivalent';

function requireCondition(condition, message) {
    if (!condition) throw new Error(message);
}

function digest(bytes) {
    return createHash('sha256').update(bytes).digest('hex');
}

function boundsOf(vertices) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let offset = 0; offset < vertices.length; offset += floatsPerVertex) {
        for (let axis = 0; axis < 3; ++axis) {
            min[axis] = Math.min(min[axis], vertices[offset + axis]);
            max[axis] = Math.max(max[axis], vertices[offset + axis]);
        }
    }
    return { min, max };
}

function dataHashes(vertices, indices) {
    const vertexBytes = Buffer.alloc(vertices.byteLength);
    const indexBytes = Buffer.alloc(indices.byteLength);
    vertices.forEach((value, index) => vertexBytes.writeFloatLE(value, index * 4));
    indices.forEach((value, index) => indexBytes.writeUInt16LE(value, index * 2));
    return { vertexFloat32LE: digest(vertexBytes), indexUint16LE: digest(indexBytes) };
}

// Compare the exact float32 representation. No positional tolerance moves/merges thin features.
export function weldUnlitDory(vertices, indices) {
    requireCondition(vertices instanceof Float32Array && vertices.length % floatsPerVertex === 0,
        'Expected packed Dory float32 vertex records');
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
    requireCondition(indices.every(index => index < remap.length), 'Dory source index is out of range');
    return { vertices: new Float32Array(result), indices: Uint32Array.from(indices, index => remap[index]) };
}

function materialIndex(vertices, vertex, parts) {
    return parts.findIndex(part => part.linearColor.every((value, channel) =>
        Math.fround(value) === vertices[vertex * floatsPerVertex + 6 + channel]));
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
        requireCondition(groups[part].length > 0, 'Simplification removed a complete Dory color part');
        const localIndices = new Uint32Array(groups[part]);
        const [remap, count] = optimize ? MeshoptEncoder.reorderMesh(localIndices, true, false) :
            MeshoptSimplifier.compactMesh(localIndices);
        const localVertices = new Float32Array(count * floatsPerVertex);
        for (let old = 0; old < remap.length; ++old) {
            if (remap[old] !== 0xffffffff) {
                localVertices.set(vertices.subarray(old * floatsPerVertex, (old + 1) * floatsPerVertex),
                    remap[old] * floatsPerVertex);
            }
        }
        const vertexOffset = packed.length / floatsPerVertex;
        materialParts.push({ name: sourceParts[part].name, vertexOffset, vertexCount: count,
            firstIndex: packedIndices.length, indexCount: localIndices.length,
            triangleCount: localIndices.length / 3, linearColor: [...sourceParts[part].linearColor] });
        packed.push(...localVertices);
        packedIndices.push(...localIndices.map(index => index + vertexOffset));
    }
    requireCondition(packed.length / floatsPerVertex < 65536, 'Prepared Dory LOD exceeds uint16 index range');
    return { vertices: new Float32Array(packed), indices: new Uint16Array(packedIndices), materialParts };
}

function validateAsset(asset, source) {
    const { vertices, indices } = asset;
    requireCondition(vertices.every(Number.isFinite) && indices.length > 0 && indices.length % 3 === 0 &&
        indices.every(index => index < vertices.length / floatsPerVertex), 'Invalid prepared LOD streams');
    requireCondition(new Set(indices).size === vertices.length / floatsPerVertex,
        'Prepared LOD contains unreferenced vertex records');
    const bounds = boundsOf(vertices);
    requireCondition(['min', 'max'].every(side => bounds[side].every((value, axis) =>
        value === source.info.bounds[side][axis])), `LOD lost a locked source extent: ${JSON.stringify(bounds)}`);
    for (let at = 0; at < indices.length; at += 3) {
        const a = indices[at] * floatsPerVertex;
        const b = indices[at + 1] * floatsPerVertex;
        const c = indices[at + 2] * floatsPerVertex;
        const ab = [0, 1, 2].map(axis => vertices[b + axis] - vertices[a + axis]);
        const ac = [0, 1, 2].map(axis => vertices[c + axis] - vertices[a + axis]);
        const cross = [ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
            ab[0] * ac[1] - ab[1] * ac[0]];
        requireCondition(Math.hypot(...cross) > 0, 'Prepared LOD contains a degenerate triangle');
    }
    return bounds;
}

function makeAsset(source, packed, level, preparation) {
    const bounds = validateAsset(packed, source);
    const info = { ...source.info, id: `dory-${level}-v1`, vertexCount: packed.vertices.length / floatsPerVertex,
        indexCount: packed.indices.length, triangleCount: packed.indices.length / 3,
        bounds, materialParts: packed.materialParts,
        lod: { variant: 'dory-lod-v1', level, sourceId: source.info.id, sourceVertexCount: source.info.vertexCount,
            sourceTriangleCount: source.info.triangleCount, selection: 'fixed',
            normalPolicy, ...preparation },
    };
    return { info, vertices: packed.vertices, indices: packed.indices };
}

function numberText(value) {
    return String(Number(Math.fround(value).toPrecision(9)));
}

function arrayText(values, width, formatter = String) {
    const lines = [];
    for (let index = 0; index < values.length; index += width) {
        lines.push(`            ${Array.from(values.subarray(index, index + width), formatter).join(', ')},`);
    }
    return lines.join('\n');
}

export async function prepareDoryLods(sourceDirectory) {
    const require = createRequire(import.meta.url);
    const installed = JSON.parse(readFileSync(resolve(dirname(require.resolve('meshoptimizer')), 'package.json'), 'utf8'));
    requireCondition(installed.version === meshoptimizerVersion, `Expected meshoptimizer ${meshoptimizerVersion}`);
    await Promise.all([MeshoptSimplifier.ready, MeshoptEncoder.ready]);

    const source = prepareDoryMesh(sourceDirectory);
    requireCondition(source.report.dataHashes.vertexFloat32LE === sourceVertexHash &&
        source.report.dataHashes.indexUint16LE === sourceIndexHash, 'Reviewed prepared Dory data changed');
    const welded = weldUnlitDory(source.vertices, source.indices);
    requireCondition(welded.vertices.length === 464 * floatsPerVertex && welded.indices.length === 2106,
        'Reviewed Dory exact weld counts changed');
    const assets = { welded: makeAsset(source,
        compactByMaterial(welded.vertices, welded.indices, source.info.materialParts, false), 'welded',
        { method: 'exact-position-color-weld', trianglesSimplified: false, cacheOptimized: false,
            targetTriangleCount: 702, measuredError: 0, errorMetric: 'exact triangle positions and colors' }) };

    const count = welded.vertices.length / floatsPerVertex;
    const positions = new Float32Array(count * 3);
    const colors = new Float32Array(count * 3);
    const locks = new Uint8Array(count);
    for (let vertex = 0; vertex < count; ++vertex) {
        positions.set(welded.vertices.subarray(vertex * floatsPerVertex, vertex * floatsPerVertex + 3), vertex * 3);
        colors.set(welded.vertices.subarray(vertex * floatsPerVertex + 6, vertex * floatsPerVertex + 9), vertex * 3);
        for (let axis = 0; axis < 3; ++axis) {
            if (positions[vertex * 3 + axis] === source.info.bounds.min[axis] ||
                positions[vertex * 3 + axis] === source.info.bounds.max[axis]) locks[vertex] = 1;
        }
    }
    // A locked tip alone can disappear when every incident triangle collapses.
    // Protect one complete source face per extremal vertex to retain the fin/tail extent.
    const endpointLocks = locks.slice();
    const protectedTriangles = new Set();
    for (let vertex = 0; vertex < count; ++vertex) {
        if (endpointLocks[vertex] === 0) continue;
        let best = -1;
        let bestArea = -1;
        for (let at = 0; at < welded.indices.length; at += 3) {
            if (![0, 1, 2].some(corner => welded.indices[at + corner] === vertex)) continue;
            const a = welded.indices[at] * 3;
            const b = welded.indices[at + 1] * 3;
            const c = welded.indices[at + 2] * 3;
            const ab = [0, 1, 2].map(axis => positions[b + axis] - positions[a + axis]);
            const ac = [0, 1, 2].map(axis => positions[c + axis] - positions[a + axis]);
            const area = Math.hypot(ab[1] * ac[2] - ab[2] * ac[1], ab[2] * ac[0] - ab[0] * ac[2],
                ab[0] * ac[1] - ab[1] * ac[0]);
            if (area > bestArea) {
                best = at;
                bestArea = area;
            }
        }
        requireCondition(best >= 0 && bestArea > 0, 'Source extent has no usable incident triangle');
        protectedTriangles.add(best / 3);
        for (let corner = 0; corner < 3; ++corner) locks[welded.indices[best + corner]] = 1;
    }
    const flags = ['Permissive'];
    for (const { level, targetTriangles, targetError, colorWeight } of levels) {
        const attributeWeights = [colorWeight, colorWeight, colorWeight];
        const [indices, measuredError] = MeshoptSimplifier.simplifyWithAttributes(welded.indices,
            positions, 3, colors, 3, attributeWeights, locks, targetTriangles * 3, targetError, flags);
        requireCondition(indices.length < welded.indices.length && measuredError <= targetError,
            `Dory ${level} simplification did not meet its error policy`);
        const packed = compactByMaterial(welded.vertices, indices, source.info.materialParts, true);
        assets[level] = makeAsset(source, packed, level,
            { method: 'meshoptimizer-attribute-simplification', meshoptimizerVersion,
                trianglesSimplified: true, cacheOptimized: true, targetTriangleCount: targetTriangles,
                targetError, measuredError, errorMetric: 'normalized combined position and RGB approximation; not a pixel bound',
                attributeWeights, flags, lockedVertices: locks.reduce((sum, value) => sum + Number(value !== 0), 0),
                protectedSourceTriangles: [...protectedTriangles].sort((a, b) => a - b),
                positionsUpdated: false, colorsUpdated: false, outputPaletteValidated: true });
    }

    const report = { version: 1, variant: 'dory-lod-preparation-v1', tool: { name: 'meshoptimizer', version: meshoptimizerVersion },
        sourceFiles: source.report.sourceFiles, referenceDataHashes: source.report.dataHashes,
        sharedFrame: { pivot: source.info.pivot, localForward: source.info.localForward, localUp: source.info.localUp,
            normalizedLength: source.info.normalizedLength, bounds: source.info.bounds,
            recenteredPerLod: false, rescaledPerLod: false, shaderGeometryScaleIncluded: false },
        welding: { sourceVertices: 1400, resultVertices: 464, key: 'exact float32 position and RGB bits',
            positionalTolerance: 0, normalPolicy },
        levels: Object.fromEntries(Object.entries(assets).map(([level, asset]) => [level, {
            asset: asset.info, uploadBytes: { vertices: asset.vertices.byteLength, indices: asset.indices.byteLength,
                total: asset.vertices.byteLength + asset.indices.byteLength }, dataHashes: dataHashes(asset.vertices, asset.indices),
        }])),
    };
    const entries = Object.entries(assets).map(([level, asset]) => `    ${level}: {\n` +
        `        info: ${JSON.stringify(asset.info, null, 4).replaceAll('\n', '\n        ')},\n` +
        '        vertices: new Float32Array([\n' + arrayText(asset.vertices, floatsPerVertex, numberText) + '\n        ]),\n' +
        '        indices: new Uint16Array([\n' + arrayText(asset.indices, 18) + '\n        ]),\n    },');
    const dataModule = '// Generated by tools/dory-lod/prepareDoryLods.mjs; do not edit numeric arrays.\n' +
        '// CC BY 4.0 Fish by rkuhlf. See LOD-ATTRIBUTION.md and dory-lod-preparation.json.\n' +
        '// Optimized normals are retained for layout compatibility only. This asset is unlit.\n\n' +
        'export const DORY_LOD_ASSETS = {\n' + entries.join('\n') + '\n} as const;\n';
    const attribution = '# Dory LOD asset attribution\n\n' +
        `Based on [Fish](${source.info.source.url}) by [rkuhlf](${source.info.source.authorURL}), ` +
        `licensed under [CC BY 4.0](${source.info.source.licenseURL}).\n\n` +
        'The original notice remains in `source-license.txt`. `ATTRIBUTION.md` documents the initial static Dory adaptation. ' +
        'No endorsement by the author is implied.\n\n' +
        '## Additional changes for these unlit LODs\n\n' +
        '- Merged exactly equal position/color vertex records while retaining the reference triangle positions and colors.\n' +
        '- Produced medium and low meshes using offline RGB-aware meshoptimizer simplification with endpoint locks.\n' +
        '- Preserved the original three constant colors and common pivot, axes, bounds and model scale.\n' +
        '- Compacted each mesh into a shared indexed asset; optimized simplified index/vertex ordering for GPU rendering.\n' +
        '- Kept a representative original unit normal only for the existing 36-byte layout. These normals do not preserve ' +
        'the reference lighting behavior; the LODs are for the current unlit shader.\n\n' +
        'Counts, settings, source/output hashes and approximation errors are in `dory-lod-preparation.json`. ' +
        'The reference `doryData.ts` and its preparation record remain unchanged.\n';
    return { assets, report, files: { 'doryLodData.ts': dataModule,
        'dory-lod-preparation.json': JSON.stringify(report, null, 4) + '\n', 'LOD-ATTRIBUTION.md': attribution } };
}

async function main() {
    const [sourceDirectory, outputDirectory, ...extra] = process.argv.slice(2);
    if (!sourceDirectory || extra.length) {
        throw new Error('Usage: node tools/dory-lod/prepareDoryLods.mjs <extracted-fish-directory> [output-directory]');
    }
    const output = outputDirectory ? resolve(outputDirectory) : fileURLToPath(new URL('../../src/assets/dory/', import.meta.url));
    const prepared = await prepareDoryLods(resolve(sourceDirectory));
    mkdirSync(output, { recursive: true });
    for (const [name, contents] of Object.entries(prepared.files)) writeFileSync(resolve(output, name), contents);
    for (const [level, { info }] of Object.entries(prepared.assets)) {
        console.log(`Dory ${level}: ${info.vertexCount} vertices, ${info.indexCount} indices, ${info.triangleCount} triangles.`);
    }
    console.log(`Output: ${output}`);
}

if (process.argv[1] && import.meta.url === pathToFileURL(resolve(process.argv[1])).href) {
    main().catch(error => {
        console.error(error instanceof Error ? error.message : String(error));
        process.exitCode = 1;
    });
}
