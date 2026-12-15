import { existsSync, readFileSync } from 'node:fs';
import { expect, it } from 'vitest';

const wasm = new URL('../../public/zipp/zipp_wasm_bg.wasm', import.meta.url);

// Run the prelude on the actual VM. Node's eval alone would accept the
// destructuring that used to break named imports in the sandbox.
it.skipIf(!existsSync(wasm))('binds named and aliased imports beside a default import in the entry script', async () => {
  const glue = new URL('zipp_wasm.js', wasm).href;
  const { initSync, Engine } = await import(/* @vite-ignore */ glue);
  initSync({ module: readFileSync(wasm) });
  const prelude = readFileSync(new URL('../../src/sandbox/guest/prelude.js', import.meta.url), 'utf8');
  const source = `import path, { basename as leaf, dirname, "sep" as separator } from "node:path";
    const file = path.join("project", "index.js");
    [leaf(file), dirname(file), separator]`;
  const vm = new Engine();
  try {
    vm.initScript(`var __coder_input = { cwd: "/", env: {}, stdin: "" }, __coder_argv = [],
      __coder_file = "/main.mjs", __coder_source = ${JSON.stringify(source)};
      ${prelude}
      __coder_main();`);
    const result = JSON.parse(vm.evalInContext('__coder_finish()'));
    expect(result.error).toBeUndefined();
    expect(JSON.parse(result.value)).toEqual(['index.js', 'project', '/']);
  } finally {
    vm.dispose();
    vm.free();
  }
});
