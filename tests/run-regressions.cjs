/** Compile the plugin in isolation and run its regression tests with a synthetic Joplin API. */
const { execFileSync } = require('node:child_process');
const { mkdtempSync, rmSync } = require('node:fs');
const { tmpdir } = require('node:os');
const path = require('node:path');

const root = path.resolve(__dirname, '..');
const output = mkdtempSync(path.join(tmpdir(), 'jarvis-tests-'));
try {
  execFileSync(process.execPath, [require.resolve('typescript/bin/tsc'), '--outDir', output], { cwd: root, stdio: 'inherit' });
  execFileSync(process.execPath, ['--test', ...process.argv.slice(2)], {
    cwd: __dirname,
    stdio: 'inherit',
    env: { ...process.env, NODE_PATH: [output, path.join(root, 'node_modules')].join(path.delimiter) },
  });
} finally {
  rmSync(output, { recursive: true, force: true });
}
