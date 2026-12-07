// Network-only state. Local simulation state still stores velocity in its second vec4.
struct NetworkBoidState {
    positionAndActive: vec4<f32>,
    orientationQuat: vec4<f32>,
};

const NETWORK_ORIENTATION_EPSILON_SQUARED: f32 = 1.0e-12;
// Only the numerical neighborhood of a reversal uses the deterministic two-swing path.
const NETWORK_REVERSAL_DOT: f32 = -0.999999;

fn hasNetworkOrientation(q: vec4<f32>) -> bool {
    let lengthSquared = dot(q, q);
    return lengthSquared > 0.5 && lengthSquared < 1.5;
}

fn normalizeNetworkQuaternion(q: vec4<f32>) -> vec4<f32> {
    let lengthSquared = dot(q, q);
    if (!(lengthSquared > NETWORK_ORIENTATION_EPSILON_SQUARED && lengthSquared < 1.0e20)) {
        return vec4f(0.0);
    }
    return q * inverseSqrt(lengthSquared);
}

fn rotateNetworkVector(q: vec4<f32>, value: vec3<f32>) -> vec3<f32> {
    let twiceCross = 2.0 * cross(q.xyz, value);
    return value + q.w * twiceCross + cross(q.xyz, twiceCross);
}

// Hamilton product: a world-space delta is multiplied on the left of the body rotation.
fn multiplyNetworkQuaternions(left: vec4<f32>, right: vec4<f32>) -> vec4<f32> {
    return vec4f(left.w * right.xyz + right.w * left.xyz + cross(left.xyz, right.xyz),
        left.w * right.w - dot(left.xyz, right.xyz));
}

fn networkQuaternionFromAxes(x: vec3<f32>, y: vec3<f32>, z: vec3<f32>) -> vec4<f32> {
    let trace = x.x + y.y + z.z;
    var q: vec4<f32>;
    if (trace > 0.0) {
        let scale = 2.0 * sqrt(1.0 + trace);
        q = vec4f((y.z - z.y) / scale, (z.x - x.z) / scale,
            (x.y - y.x) / scale, 0.25 * scale);
    } else if (x.x > y.y && x.x > z.z) {
        let scale = 2.0 * sqrt(1.0 + x.x - y.y - z.z);
        q = vec4f(0.25 * scale, (y.x + x.y) / scale,
            (z.x + x.z) / scale, (y.z - z.y) / scale);
    } else if (y.y > z.z) {
        let scale = 2.0 * sqrt(1.0 + y.y - x.x - z.z);
        q = vec4f((y.x + x.y) / scale, 0.25 * scale,
            (z.y + y.z) / scale, (z.x - x.z) / scale);
    } else {
        let scale = 2.0 * sqrt(1.0 + z.z - x.x - y.y);
        q = vec4f((z.x + x.z) / scale, (z.y + y.z) / scale,
            0.25 * scale, (x.y - y.x) / scale);
    }
    return normalizeNetworkQuaternion(q);
}

fn initializeNetworkOrientation(direction: vec3<f32>) -> vec4<f32> {
    let lengthSquared = dot(direction, direction);
    if (!(lengthSquared > NETWORK_ORIENTATION_EPSILON_SQUARED && lengthSquared < 1.0e20)) {
        return vec4f(0.0);
    }
    let forward = direction * inverseSqrt(lengthSquared);
    var up = NETWORK_SCENE_UP - forward * dot(NETWORK_SCENE_UP, forward);
    if (dot(up, up) < 1.0e-6) {
        // Deterministic least-aligned axis. This fallback is needed only at initialization.
        let magnitude = abs(forward);
        var axis = vec3f(1.0, 0.0, 0.0);
        if (magnitude.y < magnitude.x && magnitude.y <= magnitude.z) {
            axis = vec3f(0.0, 1.0, 0.0);
        } else if (magnitude.z < magnitude.x && magnitude.z < magnitude.y) {
            axis = vec3f(0.0, 0.0, 1.0);
        }
        up = axis - forward * dot(axis, forward);
    }
    let x = normalize(cross(up, forward));
    let y = cross(forward, x);
    return networkQuaternionFromAxes(x, y, forward);
}

fn networkSwing(fromDirection: vec3<f32>, toDirection: vec3<f32>) -> vec4<f32> {
    return normalizeNetworkQuaternion(vec4f(cross(fromDirection, toDirection),
        1.0 + clamp(dot(fromDirection, toDirection), -1.0, 1.0)));
}

fn transportNetworkOrientation(previous: vec4<f32>, direction: vec3<f32>) -> vec4<f32> {
    let lengthSquared = dot(direction, direction);
    if (!(lengthSquared > NETWORK_ORIENTATION_EPSILON_SQUARED && lengthSquared < 1.0e20)) {
        return previous;
    }
    if (!hasNetworkOrientation(previous)) {
        return initializeNetworkOrientation(direction);
    }
    let forward = direction * inverseSqrt(lengthSquared);
    let oldForward = normalize(rotateNetworkVector(previous, vec3f(0.0, 0.0, 1.0)));
    var swing: vec4<f32>;
    if (dot(oldForward, forward) <= NETWORK_REVERSAL_DOT) {
        // Two well-conditioned swings reach the actual target, including near reversals.
        // Roll at a reversal is a policy choice; a unique turn cannot be recovered from positions.
        let intermediate = normalize(rotateNetworkVector(previous, vec3f(1.0, 0.0, 0.0)));
        swing = multiplyNetworkQuaternions(networkSwing(intermediate, forward),
            networkSwing(oldForward, intermediate));
    } else {
        swing = networkSwing(oldForward, forward);
    }
    var result = normalizeNetworkQuaternion(multiplyNetworkQuaternions(swing, previous));
    if (dot(result, previous) < 0.0) {
        result = -result;
    }
    return result;
}

fn networkRenderOrientation(q: vec4<f32>) -> vec4<f32> {
    if (hasNetworkOrientation(q)) {
        return q;
    }
    return NETWORK_DEFAULT_ORIENTATION;
}

fn interpolateNetworkOrientation(previous: vec4<f32>, current: vec4<f32>, factor: f32) -> vec4<f32> {
    if (!hasNetworkOrientation(previous) || !hasNetworkOrientation(current)) {
        return networkRenderOrientation(current);
    }
    let t = clamp(factor, 0.0, 1.0);
    if (t == 0.0) {
        return previous;
    }
    if (t == 1.0) {
        return current;
    }
    var alignedCurrent = current;
    if (dot(previous, alignedCurrent) < 0.0) {
        alignedCurrent = -alignedCurrent;
    }
    return normalizeNetworkQuaternion(mix(previous, alignedCurrent, t));
}
