import test from 'node:test';
import assert from 'node:assert/strict';
import { add, axisAngle, cross, determinant, directionErrorDegrees, dot, identity,
    initialFrame, length, multiply, nlerpReference, quaternion, quaternionErrorDegrees,
    quaternionMatrix, randomDirection, scale, seededRandom, slerpReference, transform,
    transportedFrame, unit } from './orientationReference.mjs';

const near = (a, b, tolerance = 1e-10) => assert.ok(Math.abs(a - b) <= tolerance, `${a} != ${b}`);
const vectorNear = (a, b) => a.forEach((value, i) => near(value, b[i]));
function properRotation(matrix) {
    const axes = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(axis => transform(matrix, axis));
    axes.forEach(axis => near(length(axis), 1));
    near(dot(axes[0], axes[1]), 0); near(dot(axes[0], axes[2]), 0); near(dot(axes[1], axes[2]), 0);
    near(determinant(matrix), 1);
    vectorNear(cross(axes[0], axes[1]), axes[2]);
}

test('CPU oracle agrees with known quarter-turn matrices and Hamilton quaternion axes', () => {
    for (const [axis, input, expected] of [
        [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
        [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
    ]) {
        vectorNear(transform(axisAngle(axis, Math.PI / 2), input), expected);
        vectorNear(transform(quaternionMatrix(quaternion(axis, Math.PI / 2)), input), expected);
    }
});

test('CPU oracle projected-up frames are proper for all signed axes and pole neighborhoods', () => {
    for (const direction of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
        [1e-9, -1e-9, 1], [1e-9, 1e-9, -1]]) {
        const frame = initialFrame(direction);
        properRotation(frame);
        vectorNear(transform(frame, [0, 0, 1]), unit(direction));
    }
});

test('CPU matrix transport preserves a proper frame through an exact reversal and a vertical loop', () => {
    let frame = initialFrame([1, 0, 0]);
    frame = transportedFrame(frame, [-1, 0, 0]);
    properRotation(frame); vectorNear(transform(frame, [0, 0, 1]), [-1, 0, 0]);
    for (let i = 0; i < 1024; ++i) {
        const theta = Math.PI + 2 * Math.PI * i / 1024;
        const forward = [Math.cos(theta), 0, Math.sin(theta)];
        frame = transportedFrame(frame, forward);
        properRotation(frame);
        assert.ok(directionErrorDegrees(transform(frame, [0, 0, 1]), forward) < 0.00001);
    }
});

test('CPU quaternion matrix and Rodrigues rotation agree for deterministic random rotations', () => {
    const random = seededRandom();
    for (let i = 0; i < 512; ++i) {
        const axis = randomDirection(random), angle = (2 * random() - 1) * Math.PI;
        const qMatrix = quaternionMatrix(quaternion(axis, angle)), matrix = axisAngle(axis, angle);
        qMatrix.forEach((value, j) => near(value, matrix[j]));
        properRotation(qMatrix);
    }
});

test('CPU oracle measures sign-equivalent and non-unit quaternion inputs by physical rotation', () => {
    const q = quaternion([1, 2, 3], 1.7);
    near(quaternionErrorDegrees(q, scale(q, -3)), 0, 0.00001);
    vectorNear(transform(quaternionMatrix(scale(q, 4)), [0, 0, 1]), transform(quaternionMatrix(q), [0, 0, 1]));
    assert.throws(() => unit([0, 0, 0, 0]), RangeError);
});

test('CPU angular NLERP reference matches known endpoints and differs from constant-speed SLERP', () => {
    const a = quaternion([0, 1, 0], 0), b = quaternion([0, 1, 0], Math.PI * 0.9);
    near(quaternionErrorDegrees(nlerpReference(a, b, 0), a), 0);
    near(quaternionErrorDegrees(nlerpReference(a, b, 1), b), 0, 0.00001);
    near(quaternionErrorDegrees(nlerpReference(a, b, 0.5), slerpReference(a, b, 0.5)), 0, 0.00001);
    assert.ok(quaternionErrorDegrees(nlerpReference(a, b, 0.25), slerpReference(a, b, 0.25)) > 1);
    for (const factor of [0, 0.25, 0.5, 0.75, 1]) {
        const actual = nlerpReference(a, b, factor);
        near(length(actual), 1);
        near(quaternionErrorDegrees(actual, nlerpReference(a, scale(b, -1), factor)), 0, 0.00001);
    }
});

test('CPU world transform reference scales geometry once and keeps normals independent of translation', () => {
    const matrix = quaternionMatrix([0.5, 0.5, 0.5, 0.5]);
    vectorNear(transform(matrix, [0, 0, 1]), [1, 0, 0]);
    vectorNear(transform(matrix, [0, 1, 0]), [0, 0, 1]);
    const local = [0, 0, 1.6], center = [3, 4, 5];
    vectorNear(add(center, transform(matrix, scale(local, 0.25))), [3.4, 4, 5]);
    vectorNear(transform(matrix, [0, 1, 0]), [0, 0, 1]);
    vectorNear(transform(multiply(identity(), matrix), local), transform(matrix, local));
});
