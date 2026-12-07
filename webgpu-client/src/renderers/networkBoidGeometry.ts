export const NETWORK_BOID_VERTEX_STRIDE = 36;
export const NETWORK_BOID_PROXY_VERTEX_COUNT = 12;
export const NETWORK_BOID_PROXY_INDEX_COUNT = 12;

export interface NetworkBoidGeometry {
    // Position, normal and linear RGB. Geometry is shared by every instance.
    readonly vertices: Float32Array<ArrayBuffer>;
    readonly indices: Uint16Array<ArrayBuffer> | Uint32Array<ArrayBuffer>;
}

export interface NetworkBoidGeometryGroup {
    // Four immutable meshes. Slot % 4 selects its mesh for this client session.
    readonly meshes: readonly NetworkBoidGeometry[];
}

export type NetworkBoidGeometryInput = NetworkBoidGeometry | NetworkBoidGeometryGroup;

export function createNetworkBoidProxy(): NetworkBoidGeometry {
    // Model-local +Z is the nose, +Y is dorsal. Scale is applied in the shader once.
    const nose = [0, 0, 1.6];
    const left = [-0.7, -0.45, -1];
    const right = [0.7, -0.45, -1];
    const top = [0, 0.45, -1];
    const faces = [[nose, left, right], [nose, top, left], [nose, right, top], [left, top, right]];
    const vertices = new Float32Array(NETWORK_BOID_PROXY_VERTEX_COUNT * 9);
    const indices = new Uint16Array(NETWORK_BOID_PROXY_INDEX_COUNT);

    // Flat normals deliberately duplicate the four corners across faces.
    // These twelve static vertices are shared by every network slot.
    let vertex = 0;
    for (const [a, b, c] of faces) {
        const ab = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        const ac = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        const normal = [ab[1] * ac[2] - ab[2] * ac[1],
            ab[2] * ac[0] - ab[0] * ac[2], ab[0] * ac[1] - ab[1] * ac[0]];
        const length = Math.hypot(...normal);
        const unitNormal = normal.map(value => value / length);
        // Preserve the proxy's existing display colors under the linear mesh-color contract.
        let color = [0.88, 0.66, 0.35];
        if (unitNormal[1] > 0) color = [0.16, 0.72, 0.60];
        if (unitNormal[2] < -0.5) color = [0.15, 0.34, 0.62];
        const linearColor = color.map(value => value <= 0.04045 ? value / 12.92 : ((value + 0.055) / 1.055) ** 2.4);
        for (const position of [a, b, c]) {
            vertices.set(position, vertex * 9);
            vertices.set(unitNormal, vertex * 9 + 3);
            vertices.set(linearColor, vertex * 9 + 6);
            indices[vertex] = vertex;
            ++vertex;
        }
    }
    return { vertices, indices };
}
