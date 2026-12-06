import { mkdirSync, writeFileSync } from 'node:fs';
import { delimiter, resolve } from 'node:path';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('../../../', import.meta.url));
const source = resolve(root, 'webgpu-client/src');
const output = resolve(root, '.xr-test/o2/client');
mkdirSync(output, { recursive: true });
writeFileSync(resolve(output, 'package.json'), '{"type":"commonjs"}\n');

const compile = spawnSync(process.execPath, [resolve(root, 'webgpu-client/node_modules/typescript/bin/tsc'),
    '--target', 'ES2022', '--module', 'commonjs', '--moduleResolution', 'node', '--noCheck',
    '--rootDir', source, '--outDir', output,
    resolve(source, 'stage/networkStage.ts'), resolve(source, 'renderers/networkRenderer.ts'),
    resolve(source, 'diagnostics/networkDiagnostics.ts'), resolve(source, 'diagnostics/sessionDiagnostics.ts')],
{ cwd: root, stdio: 'inherit' });
if (compile.error) console.error(compile.error.message);
if (compile.status !== 0) process.exit(compile.status ?? 1);

const tests = spawnSync(process.execPath, ['--test',
    resolve(root, 'webgpu-client/tests/networkPresentation/networkPresentation.test.mjs')],
{ cwd: root, stdio: 'inherit', env: { ...process.env,
    NODE_PATH: [resolve(root, 'webgpu-client/node_modules'), process.env.NODE_PATH].filter(Boolean).join(delimiter) } });
if (tests.error) console.error(tests.error.message);
process.exitCode = tests.status ?? 1;
