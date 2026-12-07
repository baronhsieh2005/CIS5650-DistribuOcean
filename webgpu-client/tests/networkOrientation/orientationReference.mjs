// Test-only double-precision reference. Matrices are row-major; production WGSL
// uses quaternion-vector products, so the forward/up checks use a separate path.
export const dot = (a, b) => a.reduce((sum, value, i) => sum + value * b[i], 0);
export const length = a => Math.hypot(...a);
export const scale = (a, value) => a.map(component => component * value);
export const add = (a, b) => a.map((component, i) => component + b[i]);
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = a => {
    const norm = length(a);
    if (!Number.isFinite(norm) || norm === 0) throw new RangeError('Reference direction must be finite and nonzero');
    return scale(a, 1 / norm);
};
export const clamp = value => Math.min(1, Math.max(-1, value));
export const identity = () => [1, 0, 0, 0, 1, 0, 0, 0, 1];
export const transform = (m, v) => [dot(m.slice(0, 3), v), dot(m.slice(3, 6), v), dot(m.slice(6, 9), v)];
export const multiply = (a, b) => Array.from({ length: 9 }, (_, index) => {
    const row = Math.floor(index / 3), column = index % 3;
    return a[row * 3] * b[column] + a[row * 3 + 1] * b[3 + column] + a[row * 3 + 2] * b[6 + column];
});
export const determinant = m => m[0] * (m[4] * m[8] - m[5] * m[7]) -
    m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);

export function axisAngle(axis, angle) {
    const [x, y, z] = unit(axis), c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
    return [t * x * x + c, t * x * y - s * z, t * x * z + s * y,
        t * x * y + s * z, t * y * y + c, t * y * z - s * x,
        t * x * z - s * y, t * y * z + s * x, t * z * z + c];
}

export function quaternion(axis, angle) {
    return [...scale(unit(axis), Math.sin(angle / 2)), Math.cos(angle / 2)];
}

export function quaternionMatrix(value) {
    const [x, y, z, w] = unit(value);
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}

export function initialFrame(direction) {
    const forward = unit(direction);
    let up = add([0, 0, 1], scale(forward, -forward[2]));
    if (dot(up, up) < 1e-12) {
        const least = forward.map(Math.abs).indexOf(Math.min(...forward.map(Math.abs)));
        const reference = [0, 0, 0]; reference[least] = 1;
        up = add(reference, scale(forward, -dot(reference, forward)));
    }
    const side = unit(cross(unit(up), forward));
    up = cross(forward, side);
    return [side[0], up[0], forward[0], side[1], up[1], forward[1], side[2], up[2], forward[2]];
}

export function transportedFrame(previous, direction) {
    const oldForward = unit(transform(previous, [0, 0, 1])), forward = unit(direction);
    const alignment = clamp(dot(oldForward, forward));
    if (alignment > 1 - 1e-14) return previous.slice();
    if (alignment < -1 + 1e-10) {
        const side = unit(transform(previous, [1, 0, 0]));
        const first = axisAngle(cross(oldForward, side), Math.PI / 2);
        const second = axisAngle(cross(side, forward), Math.acos(clamp(dot(side, forward))));
        return multiply(multiply(second, first), previous);
    }
    return multiply(axisAngle(cross(oldForward, forward), Math.acos(alignment)), previous);
}

export function slerpReference(previous, current, factor) {
    const a = unit(previous);
    let b = unit(current);
    if (dot(a, b) < 0) b = scale(b, -1);
    const angle = Math.acos(clamp(dot(a, b)));
    if (angle < 1e-10) return a;
    return add(scale(a, Math.sin((1 - factor) * angle) / Math.sin(angle)),
        scale(b, Math.sin(factor * angle) / Math.sin(angle)));
}

// Evaluate the NLERP curve through its angular parameter on the SLERP arc.
// This avoids copying production's component mix/renormalization expression.
export function nlerpReference(previous, current, factor) {
    const a = unit(previous), b = unit(current);
    const angle = Math.acos(clamp(Math.abs(dot(a, b))));
    if (angle < 1e-10) return a;
    const elapsedAngle = Math.atan2(factor * Math.sin(angle), 1 - factor + factor * Math.cos(angle));
    return slerpReference(a, b, elapsedAngle / angle);
}

export const directionErrorDegrees = (a, b) => Math.acos(clamp(dot(unit(a), unit(b)))) * 180 / Math.PI;
export const quaternionErrorDegrees = (a, b) => 2 * Math.acos(clamp(Math.abs(dot(unit(a), unit(b))))) * 180 / Math.PI;

export function seededRandom(seed = 0x5650b2) {
    let state = seed >>> 0;
    return () => {
        state ^= state << 13; state ^= state >>> 17; state ^= state << 5;
        return (state >>> 0) / 0x100000000;
    };
}

export function randomDirection(random) {
    const z = 2 * random() - 1, angle = random() * Math.PI * 2, radius = Math.sqrt(Math.max(0, 1 - z * z));
    return [radius * Math.cos(angle), radius * Math.sin(angle), z];
}
