import type { NetworkBoidGeometry } from '../../renderers/networkBoidGeometry';
import { DORY_INDICES, DORY_VERTICES, DORY_MESH_INFO as DORY_REFERENCE_INFO } from './doryData';
import { DORY_LOD_ASSETS } from './doryLodData';

export const DORY_LOD_LEVELS = ['reference', 'welded', 'medium', 'low'] as const;
export type DoryMeshLod = typeof DORY_LOD_LEVELS[number];

const geometryOf = (asset: NetworkBoidGeometry): NetworkBoidGeometry => ({
    vertices: asset.vertices, indices: asset.indices,
});
const assets = {
    reference: {
        geometry: { vertices: DORY_VERTICES, indices: DORY_INDICES },
        info: { ...DORY_REFERENCE_INFO,
            lod: { variant: 'dory-lod-v1', level: 'reference', sourceTriangleCount: 702,
                normalPolicy: 'original baked normals; reference asset is unchanged' } },
    },
    welded: { geometry: geometryOf(DORY_LOD_ASSETS.welded), info: DORY_LOD_ASSETS.welded.info },
    medium: { geometry: geometryOf(DORY_LOD_ASSETS.medium), info: DORY_LOD_ASSETS.medium.info },
    low: { geometry: geometryOf(DORY_LOD_ASSETS.low), info: DORY_LOD_ASSETS.low.info },
};

export function getDoryMesh(level: DoryMeshLod) {
    return assets[level];
}

export function selectDoryMesh(params: URLSearchParams) {
    const values = params.getAll('meshLod');
    if (values.length > 1 || values.some(value => !DORY_LOD_LEVELS.includes(value as DoryMeshLod))) {
        throw new RangeError('meshLod must be reference, welded, medium or low and specified only once');
    }
    return getDoryMesh((values[0] ?? 'welded') as DoryMeshLod);
}

function pageSelection() {
    const params = typeof window === 'undefined' ? new URLSearchParams() : new URL(window.location.href).searchParams;
    const requested = params.get('meshLod');
    try {
        return { asset: selectDoryMesh(params), requested, error: null };
    } catch (error) {
        // Keep module loading/report creation available. The existing assignment failure
        // path surfaces an invalid choice before a renderer is allocated or READY is sent.
        return { asset: getDoryMesh('welded'), requested,
            error: error instanceof Error ? error : new Error(String(error)) };
    }
}

// Capture one fixed choice per page load so metadata and geometry cannot diverge
// if the address bar changes after Connect. CPU arrays are shared by contract.
const selected = pageSelection();
export const DORY_MESH_INFO = { ...selected.asset.info,
    lod: { ...selected.asset.info.lod, selection: 'fixed', requested: selected.requested,
        valid: selected.error === null, error: selected.error?.message ?? null } };

export function createDoryGeometry(): NetworkBoidGeometry {
    if (selected.error) throw selected.error;
    return selected.asset.geometry;
}
