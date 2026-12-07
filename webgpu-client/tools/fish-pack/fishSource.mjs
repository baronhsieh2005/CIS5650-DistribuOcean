import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { mat4d, vec3d, vec4d } from 'wgpu-matrix';

export const sourceHashes = {
    'scene.gltf': '7a7bba7cbb0fb1d26604ab9f5091c48b2802d4a2157074c42543f3ef74b02a9c',
    'scene.bin': '8af2079289fd6babea40586d9abc23c5ffd6c668fb69d9477d57c49353af9206',
    'license.txt': '3c95aa0f150208d4bc65aee996f2621fd9645e5b746d26a47715f6239b2ed717',
};
export const fishDefinitions = {
    brown: { name: 'Brown fish', rootNode: 3, rootName: 'BrownFishArmature_13', skinIndex: 0,
        jointCount: 13, meshNodes: [7, 8], meshes: [0, 1], materials: ['BrownFish', 'RedPart'],
        vertexCount: 1559, triangleCount: 814, exportName: 'BROWN_FISH_ASSETS' },
    clown: { name: 'Clown fish', rootNode: 21, rootName: 'ClownFishArmature_23', skinIndex: 1,
        jointCount: 9, meshNodes: [25, 26, 27], meshes: [2, 3, 4],
        materials: ['ClownFishOrange', 'ClownFishWhite', 'ClownFishBlack'],
        vertexCount: 1735, triangleCount: 890, exportName: 'CLOWN_FISH_ASSETS' },
    tuna: { name: 'Tuna', rootNode: 36, rootName: 'TunaArmature_33', skinIndex: 2,
        jointCount: 9, meshNodes: [40, 41], meshes: [5, 6], materials: ['Fish', 'FishUnderside'],
        vertexCount: 1441, triangleCount: 753, exportName: 'TUNA_FISH_ASSETS' },
};
export const floatsPerVertex = 9;
const normalizedLength = 2.6;
const sourceURL = 'https://sketchfab.com/3d-models/fish-5a2b7976ef5c44658de22e98bf381277';
const authorURL = 'https://sketchfab.com/rkuhlf';
const licenseURL = 'https://creativecommons.org/licenses/by/4.0/';

export function requireCondition(condition, message) {
    if (!condition) throw new Error(message);
}

export function digest(bytes) {
    return createHash('sha256').update(bytes).digest('hex');
}

function nodeMatrix(node) {
    if (node.matrix) return new Float64Array(node.matrix);
    const translation = mat4d.translation(node.translation ?? [0, 0, 0]);
    const rotation = mat4d.fromQuat(node.rotation ?? [0, 0, 0, 1]);
    const scale = mat4d.scaling(node.scale ?? [1, 1, 1]);
    return mat4d.multiply(translation, mat4d.multiply(rotation, scale));
}

function boundsOfPositions(positions) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (const position of positions) {
        for (let axis = 0; axis < 3; ++axis) {
            min[axis] = Math.min(min[axis], position[axis]);
            max[axis] = Math.max(max[axis], position[axis]);
        }
    }
    return { min, max };
}

export function boundsOf(vertices) {
    const positions = [];
    for (let at = 0; at < vertices.length; at += floatsPerVertex) positions.push(vertices.subarray(at, at + 3));
    return boundsOfPositions(positions);
}

export function readReviewedFishSource(sourceDirectory) {
    const files = {};
    for (const [name, expected] of Object.entries(sourceHashes)) {
        const bytes = readFileSync(resolve(sourceDirectory, name));
        requireCondition(digest(bytes) === expected, `Unreviewed Fish source: ${name} SHA-256 differs`);
        files[name] = bytes;
    }
    const document = JSON.parse(files['scene.gltf'].toString('utf8'));
    const bytes = files['scene.bin'];
    requireCondition(document.asset.version === '2.0' && document.buffers.length === 1 &&
        document.buffers[0].uri === 'scene.bin' && document.buffers[0].byteLength === bytes.length,
    'Expected one external glTF 2.0 binary buffer');
    requireCondition(!document.extensionsRequired?.length && !document.extensionsUsed?.length &&
        !document.images?.length && !document.textures?.length, 'Unexpected Fish texture or extension dependency');

    function accessor(index, type, componentType) {
        const description = document.accessors[index];
        requireCondition(description && description.type === type && description.componentType === componentType &&
            !description.sparse && !description.normalized, `Unsupported accessor ${index}`);
        const view = document.bufferViews[description.bufferView];
        requireCondition(view?.buffer === 0, `Unexpected buffer in accessor ${index}`);
        const width = { SCALAR: 1, VEC3: 3, VEC4: 4, MAT4: 16 }[type];
        const componentBytes = componentType === 5123 ? 2 : 4;
        const recordBytes = width * componentBytes;
        const stride = view.byteStride ?? recordBytes;
        const offset = (view.byteOffset ?? 0) + (description.byteOffset ?? 0);
        const end = offset + (description.count - 1) * stride + recordBytes;
        requireCondition(Number.isInteger(description.count) && description.count > 0 && stride >= recordBytes &&
            stride % componentBytes === 0 && offset % componentBytes === 0 &&
            end <= (view.byteOffset ?? 0) + view.byteLength && end <= bytes.length, `Out-of-range accessor ${index}`);
        const values = [];
        for (let index = 0; index < description.count; ++index) {
            const record = [];
            for (let component = 0; component < width; ++component) {
                const at = offset + index * stride + component * componentBytes;
                const value = componentType === 5126 ? bytes.readFloatLE(at) :
                    componentType === 5125 ? bytes.readUInt32LE(at) : bytes.readUInt16LE(at);
                requireCondition(Number.isFinite(value), 'Non-finite accessor value');
                record.push(value);
            }
            values.push(record);
        }
        return values;
    }

    const world = new Map();
    function visit(index, parent) {
        requireCondition(!world.has(index), 'Unexpected shared node or cycle in the reviewed scene');
        const node = document.nodes[index];
        const transform = mat4d.multiply(parent, nodeMatrix(node));
        world.set(index, transform);
        for (const child of node.children ?? []) visit(child, transform);
    }
    for (const index of document.scenes[document.scene ?? 0].nodes) visit(index, mat4d.identity());
    return { document, files, world, accessor };
}

// axisCorrection is supplied explicitly after inspecting the authored fish-local frame.
export function prepareFishReference(source, species, axisCorrection) {
    const definition = fishDefinitions[species];
    requireCondition(definition, `Unsupported reviewed fish: ${species}`);
    requireCondition(axisCorrection?.length === 3 && axisCorrection.every(value => value === 1 || value === -1) &&
        axisCorrection.reduce((product, value) => product * value, 1) === 1,
    'Expected an explicitly reviewed proper diagonal axis correction');
    const { document, world, accessor } = source;
    requireCondition(document.nodes[definition.rootNode].name === definition.rootName, 'Fish armature root differs');
    const rootInverse = mat4d.inverse(world.get(definition.rootNode));
    const skin = document.skins[definition.skinIndex];
    const inverseBind = accessor(skin.inverseBindMatrices, 'MAT4', 5126);
    requireCondition(skin.joints.length === definition.jointCount && inverseBind.length === skin.joints.length,
        'Fish skin joint count differs');
    const palette = skin.joints.map((joint, index) => {
        requireCondition(world.has(joint), `Missing joint ${joint}`);
        return mat4d.multiply(world.get(joint), inverseBind[index]);
    });

    const records = [];
    const indices = [];
    const materialParts = [];
    let minWeightSum = Infinity;
    let maxWeightSum = -Infinity;
    for (let part = 0; part < definition.meshNodes.length; ++part) {
        const node = document.nodes[definition.meshNodes[part]];
        requireCondition(node.mesh === definition.meshes[part] && node.skin === definition.skinIndex,
            'Unexpected fish mesh/skin assignment');
        const mesh = document.meshes[node.mesh];
        requireCondition(mesh.primitives.length === 1, 'Expected one primitive per material part');
        const primitive = mesh.primitives[0];
        requireCondition((primitive.mode ?? 4) === 4 && !primitive.targets?.length, 'Expected static triangle primitives');
        const material = document.materials[primitive.material];
        // glTF 2.0 defines the omitted baseColorFactor as opaque white in linear color space.
        const defaultColor = material.pbrMetallicRoughness?.baseColorFactor === undefined;
        const color = material.pbrMetallicRoughness?.baseColorFactor ?? [1, 1, 1, 1];
        requireCondition(material.name === definition.materials[part] && material.doubleSided &&
            (material.alphaMode ?? 'OPAQUE') === 'OPAQUE' && color.length === 4 && color[3] === 1 &&
            color.every(value => Number.isFinite(value) && value >= 0 && value <= 1), 'Unexpected fish material');
        const attributes = primitive.attributes;
        const positions = accessor(attributes.POSITION, 'VEC3', 5126);
        const normals = accessor(attributes.NORMAL, 'VEC3', 5126);
        const joints = accessor(attributes.JOINTS_0, 'VEC4', 5123);
        const weights = accessor(attributes.WEIGHTS_0, 'VEC4', 5126);
        const partIndices = accessor(primitive.indices, 'SCALAR', 5125).flat();
        requireCondition(positions.length === normals.length && positions.length === joints.length &&
            positions.length === weights.length && partIndices.length % 3 === 0 &&
            partIndices.every(index => index < positions.length), 'Mismatched fish vertex/index streams');
        const vertexOffset = records.length;
        materialParts.push({ name: material.name, vertexOffset, vertexCount: positions.length,
            firstIndex: indices.length, indexCount: partIndices.length, triangleCount: partIndices.length / 3,
            linearColor: color.slice(0, 3), baseColorSource: defaultColor ? 'glTF-default-white' : 'authored-factor' });
        for (let vertex = 0; vertex < positions.length; ++vertex) {
            const sum = weights[vertex].reduce((total, weight) => total + weight, 0);
            minWeightSum = Math.min(minWeightSum, sum);
            maxWeightSum = Math.max(maxWeightSum, sum);
            requireCondition(weights[vertex].every(weight => weight >= 0) && Math.abs(sum - 1) < 0.000001,
                'Fish skin weights are not a finite normalized blend');
            const blend = new Float64Array(16);
            for (let influence = 0; influence < 4; ++influence) {
                const joint = joints[vertex][influence];
                requireCondition(joint < palette.length, 'Fish joint index is out of range');
                const weight = weights[vertex][influence] / sum;
                for (let element = 0; element < 16; ++element) blend[element] += palette[joint][element] * weight;
            }
            const transform = mat4d.multiply(rootInverse, blend);
            requireCondition(mat4d.determinant(transform) > 1e-8, 'Fish skin transform is singular or reverses winding');
            const position = vec4d.transformMat4([...positions[vertex], 1], transform);
            const normal = vec3d.transformMat4Upper3x3(normals[vertex], mat4d.transpose(mat4d.inverse(transform)));
            requireCondition(position.every(Number.isFinite) && Math.abs(position[3] - 1) < 1e-10 &&
                normal.every(Number.isFinite) && vec3d.length(normal) > 1e-8, 'Invalid baked fish vertex');
            records.push({ position: Array.from(position.slice(0, 3)),
                normal: Array.from(vec3d.normalize(normal)), color: color.slice(0, 3) });
        }
        indices.push(...partIndices.map(index => index + vertexOffset));
    }
    requireCondition(records.length === definition.vertexCount && indices.length === definition.triangleCount * 3 &&
        Math.max(...indices) < 65536, 'Reviewed fish counts no longer match');
    const sourceBounds = boundsOfPositions(records.map(record => record.position));
    const center = sourceBounds.min.map((value, axis) => (value + sourceBounds.max[axis]) / 2);
    const uniformScale = normalizedLength / (sourceBounds.max[2] - sourceBounds.min[2]);
    requireCondition(Number.isFinite(uniformScale) && uniformScale > 0, 'Invalid fish normalized length');
    const vertices = new Float32Array(records.length * floatsPerVertex);
    records.forEach((record, vertex) => {
        const position = record.position.map((value, axis) => (value - center[axis]) * uniformScale * axisCorrection[axis]);
        const normal = record.normal.map((value, axis) => value * axisCorrection[axis]);
        vertices.set([...position, ...normal, ...record.color], vertex * floatsPerVertex);
    });
    const info = { id: `${species}-static-v1`, species, name: definition.name,
        vertexCount: vertices.length / floatsPerVertex, indexCount: indices.length, triangleCount: indices.length / 3,
        materialCount: materialParts.length, indexFormat: 'uint16', vertexStride: 36, normalizedLength,
        pivot: 'default-pose-aabb-center', pose: 'gltf-default-node-pose', localForward: '+Z', localUp: '+Y',
        colorEncoding: 'linear-srgb', shading: 'unlit-base-color', bounds: boundsOf(vertices), materialParts,
        source: { title: 'Fish', author: 'rkuhlf', url: sourceURL, authorURL, license: 'CC-BY-4.0', licenseURL },
        lod: { variant: 'fish-pack-lod-v1', level: 'reference', selection: 'fixed',
            method: 'source-default-pose', trianglesSimplified: false, cacheOptimized: false,
            normalPolicy: 'original inverse-transpose blended skin normals, normalized and axis-corrected' },
    };
    const preparation = { animationSampled: false, sourceDefaultPoseBounds: sourceBounds,
        removedArmatureWorldTransform: Array.from(world.get(definition.rootNode)), removedPivot: center,
        axisCorrection, axisCorrectionDeterminant: 1, uniformScale, shaderGeometryScaleIncluded: false,
        weightSumRange: [minWeightSum, maxWeightSum], weights: 'normalized per vertex before blended skin transform',
        normals: info.lod.normalPolicy, textureCoordinatesRetained: false, skinRetained: false, animationRetained: false,
        defaultBaseColorMaterials: materialParts.filter(part => part.baseColorSource === 'glTF-default-white').map(part => part.name) };
    return { info, vertices, indices: new Uint16Array(indices), preparation };
}
