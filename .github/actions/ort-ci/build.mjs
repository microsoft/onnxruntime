import { build } from 'esbuild';
import { readFile, mkdir, writeFile } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const root = path.dirname(fileURLToPath(import.meta.url));
const check = process.argv.includes('--check');
const actions = [
  'build-docker-image',
  'build-minimal-ort-and-run-tests',
  'run-build-script-in-docker',
  'setup-build-tools',
];

for (const action of actions) {
  const outfile = path.join(root, action, 'dist', 'index.js');
  const result = await build({
    absWorkingDir: root,
    entryPoints: [`src/${action}/index.js`],
    outfile,
    bundle: true,
    platform: 'node',
    target: 'node24',
    minify: true,
    write: false,
  });
  const contents = result.outputFiles[0].contents;
  if (check) {
    const committed = await readFile(outfile);
    if (!committed.equals(contents)) {
      throw new Error(`${action}/dist/index.js is stale. Run npm run build in .github/actions/ort-ci.`);
    }
  } else {
    await mkdir(path.dirname(outfile), { recursive: true });
    await writeFile(outfile, contents);
  }
  console.log(`${check ? 'Verified' : 'Built'} ${action}`);
}
