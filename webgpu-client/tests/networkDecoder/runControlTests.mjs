import { mkdirSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// Compile the current production control code exactly as the other network suites do.
// These tests use a GPU mock. The browser page separately executes production WGSL.
const root = fileURLToPath(new URL('../../../', import.meta.url));
const source = resolve(root, 'webgpu-client/src');
const output = resolve(root, '.decoder-test/client');
mkdirSync(output, { recursive: true });
writeFileSync(resolve(output, 'package.json'), '{"type":"commonjs"}\n');

const compile = spawnSync(process.execPath, [resolve(root, 'webgpu-client/node_modules/typescript/bin/tsc'),
    '--target', 'ES2022', '--module', 'commonjs', '--moduleResolution', 'node', '--noCheck',
    '--rootDir', source, '--outDir', output,
    resolve(source, 'renderers/networkBoidState.ts'), resolve(source, 'network/sessionWire.ts')],
{ cwd: root, stdio: 'inherit' });
if (compile.error) console.error(compile.error.message);
if (compile.status !== 0) process.exit(compile.status ?? 1);

const tests = spawnSync(process.execPath, ['--test',
    resolve(root, 'webgpu-client/tests/networkDecoder/decoderControl.test.mjs')],
{ cwd: root, stdio: 'inherit' });
if (tests.error) console.error(tests.error.message);
process.exitCode = tests.status ?? 1;
