import type { NetworkBoidGeometry, NetworkBoidGeometryGroup } from '../renderers/networkBoidGeometry';
import { DORY_LOD_LEVELS, getDoryMesh } from './dory/doryGeometry';
import { BROWN_FISH_ASSETS } from './brown/brownData';
import { CLOWN_FISH_ASSETS } from './clown/clownData';
import { TUNA_FISH_ASSETS } from './tuna/tunaData';

export const FISH_SPECIES = ['dory', 'brown', 'clown', 'tuna'] as const;
export type FishSpecies = typeof FISH_SPECIES[number];
export const FISH_MESH_LEVELS = DORY_LOD_LEVELS;
export type FishMeshLevel = typeof FISH_MESH_LEVELS[number];

const names = { dory: 'Dory', brown: 'Brown fish', clown: 'Clown fish', tuna: 'Tuna' };
const prepared = { brown: BROWN_FISH_ASSETS, clown: CLOWN_FISH_ASSETS, tuna: TUNA_FISH_ASSETS };

export function getFishMesh(species: FishSpecies, level: FishMeshLevel) {
    if (species === 'dory') return getDoryMesh(level);
    const asset = prepared[species][level];
    const geometry: NetworkBoidGeometry = { vertices: asset.vertices, indices: asset.indices };
    return { geometry, info: asset.info };
}

function makePack(level: FishMeshLevel) {
    const assets = FISH_SPECIES.map(species => getFishMesh(species, level));
    const geometry: NetworkBoidGeometryGroup = { meshes: assets.map(asset => asset.geometry) };
    return { geometry, info: {
        id: 'fish-pack-static-v1',
        speciesCount: FISH_SPECIES.length,
        assignment: { method: 'client-slot-modulo', divisor: FISH_SPECIES.length,
            scope: 'stable while the same client packet slot is retained',
            globalBoidIdentity: false },
        rendering: { method: 'strided-indexed-instancing', maxDrawsPerView: FISH_SPECIES.length,
            instanceStrideBytes: 32 * FISH_SPECIES.length, stateBytesPerSlot: 32,
            instanceCount: 'max(0, ceil((drawBound - slotRemainder) / 4))',
            workloadScope: 'O3 slot prefix, including inactive holes; not visible fish count' },
        normalizedLength: 2.6, localForward: '+Z', localUp: '+Y', shading: 'unlit-base-color',
        lod: { variant: 'fish-pack-fixed-quality-v1', level, selection: 'fixed' },
        species: assets.map((asset, slotRemainder) => ({ ...asset.info,
            species: FISH_SPECIES[slotRemainder], name: names[FISH_SPECIES[slotRemainder]], slotRemainder })),
    } };
}

const packs = {
    reference: makePack('reference'), welded: makePack('welded'),
    medium: makePack('medium'), low: makePack('low'),
};

export function getFishPack(level: FishMeshLevel) {
    return packs[level];
}

export function selectFishPack(params: URLSearchParams) {
    const values = params.getAll('meshLod');
    if (values.length > 1 || values.some(value => !FISH_MESH_LEVELS.includes(value as FishMeshLevel))) {
        throw new RangeError('meshLod must be reference, welded, medium or low and specified only once');
    }
    return getFishPack((values[0] ?? 'welded') as FishMeshLevel);
}

function pageSelection() {
    const params = typeof window === 'undefined' ? new URLSearchParams() : new URL(window.location.href).searchParams;
    const requested = params.get('meshLod');
    try {
        return { pack: selectFishPack(params), requested, error: null };
    } catch (error) {
        // Report an invalid selection through the existing initialization failure
        // path, before allocating the renderer or sending READY.
        return { pack: getFishPack('welded'), requested,
            error: error instanceof Error ? error : new Error(String(error)) };
    }
}

// One immutable quality choice for all four species for the life of this page.
// Changing quality requires a reload; no camera-distance LOD switching occurs.
const selected = pageSelection();
export const FISH_PACK_INFO = { ...selected.pack.info,
    lod: { ...selected.pack.info.lod, requested: selected.requested,
        valid: selected.error === null, error: selected.error?.message ?? null } };

export function createFishPackGeometry(): NetworkBoidGeometryGroup {
    if (selected.error) throw selected.error;
    return selected.pack.geometry;
}
