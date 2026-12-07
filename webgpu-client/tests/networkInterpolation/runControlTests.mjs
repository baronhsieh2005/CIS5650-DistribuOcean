import { mkdirSync, writeFileSync } from 'node:fs';
import { delimiter, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const source = resolve(root, 'webgpu-client/src');
const compiler = resolve(root, 'webgpu-client/node_modules/typescript/bin/tsc');

for (const directory of ['.xr-test/client', '.render-test/client']) {
    const output = resolve(root, directory);
    mkdirSync(output, { recursive: true });
    writeFileSync(resolve(output, 'package.json'), '{"type":"commonjs"}\n');
    const compile = spawnSync(process.execPath, [compiler,
        '--target', 'ES2022', '--module', 'commonjs', '--moduleResolution', 'node', '--noCheck',
        '--rootDir', source, '--outDir', output,
        resolve(source, 'stage/networkStage.ts'), resolve(source, 'renderers/networkRenderer.ts'),
        resolve(source, 'renderers/boidRenderer.ts')],
    { cwd: root, stdio: 'inherit' });
    if (compile.error) console.error(compile.error.message);
    if (compile.status !== 0) process.exit(compile.status ?? 1);
}

const dependencyPath = resolve(root, 'webgpu-client/node_modules');
const nodePath = process.env.NODE_PATH ? `${dependencyPath}${delimiter}${process.env.NODE_PATH}` : dependencyPath;
const tests = spawnSync(process.execPath, ['--test',
    resolve(root, 'webgpu-client/tests/networkInterpolation/networkInterpolation.test.mjs'),
    resolve(root, 'webgpu-client/tests/networkRenderer/networkRenderer.test.mjs')],
{ cwd: root, env: { ...process.env, NODE_PATH: nodePath }, stdio: 'inherit' });
if (tests.error) console.error(tests.error.message);
process.exitCode = tests.status ?? 1;
