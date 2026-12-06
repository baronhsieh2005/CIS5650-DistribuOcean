import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const output = resolve(root, '.xr-test/client');
mkdirSync(output, { recursive: true });
writeFileSync(resolve(output, 'package.json'), '{"type":"commonjs"}\n');

const compile = spawnSync(process.execPath, [resolve(root, 'webgpu-client/node_modules/typescript/bin/tsc'),
    '--target', 'ES2022', '--module', 'commonjs', '--moduleResolution', 'node', '--noCheck',
    '--rootDir', resolve(root, 'webgpu-client/src'), '--outDir', output,
    resolve(root, 'webgpu-client/src/webxr/startup.ts'), resolve(root, 'webgpu-client/src/networkMain.ts')],
{ cwd: root, stdio: 'inherit' });
if (compile.error) console.error(compile.error.message);
if (compile.status !== 0) process.exit(compile.status ?? 1);

const tests = spawnSync(process.execPath, ['--test',
    resolve(root, 'webgpu-client/tests/webxrSession/webxrSession.test.mjs'),
    resolve(root, 'webgpu-client/tests/webxrSession/networkMain.test.mjs')],
{ cwd: root, stdio: 'inherit' });
if (tests.error) console.error(tests.error.message);
process.exitCode = tests.status ?? 1;
