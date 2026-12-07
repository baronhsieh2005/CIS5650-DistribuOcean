import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

// These controls validate the independent CPU oracle. The browser page executes
// the production WGSL; a successful Node run is not a GPU test result.
const tests = spawnSync(process.execPath, ['--test',
    fileURLToPath(new URL('./orientationReference.test.mjs', import.meta.url))], { stdio: 'inherit' });
if (tests.error) console.error(tests.error.message);
process.exitCode = tests.status ?? 1;
