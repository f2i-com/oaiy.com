import { expect, it } from 'vitest';
import { createHash, generateKeyPairSync, sign } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { cpSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { strToU8, zipSync } from 'fflate';

it('keeps the working preview after a missing asset, a bridge failure or an extraction error', () => {
  // A sibling of scripts/ resolves the same npm packages without touching public/softn/.
  const app = process.cwd();
  const scratch = mkdtempSync(join(app, '.softn-fetch-test-'));
  try {
    cpSync(join(app, 'scripts'), join(scratch, 'scripts'), { recursive: true });
    const script = join(scratch, 'scripts', 'fetch-softn.mjs');
    const release = readFileSync(script, 'utf8').match(/const RELEASE = '(v[\d.]+)'/)[1];
    const asset = 'assets/app.js';
    const sha = bytes => createHash('sha256').update(bytes).digest('hex');
    const runtime = join(scratch, 'public', 'softn');
    const snapshot = () => Object.fromEntries(['index.html', asset, 'SOURCE.json', 'bot-bridge.js', 'bot-capture.js']
      .map(path => [path, sha(readFileSync(join(runtime, path)))]));
    function install({ html = '<html><head></head></html>', source = 'console.log(1)', missing = false, collision = false, separator = '/' } = {}) {
      const files = { 'index.html': html, [asset]: source };
      const manifest = { files: Object.fromEntries(Object.entries(files).map(([name, text]) => [name, sha(text)])) };
      if (missing) delete files[asset];
      const entries = { ...(collision ? { assets: 'not a directory' } : {}), ...files, 'runtime-manifest.json': JSON.stringify(manifest) };
      const bytes = zipSync(Object.fromEntries(Object.entries(entries).map(([name, text]) =>
        [('hosted-runtime/' + name).replaceAll('/', separator), strToU8(text)])));
      writeFileSync(join(scratch, 'softn-formlogic-runtime-' + release + '.zip'), bytes);
      return spawnSync(process.execPath, [script], { encoding: 'utf8', env: { ...process.env, SOFTN_RELEASE_DIR: scratch, SOFTN_ZIP_SHA256: sha(bytes) } });
    }

    const initial = install();
    expect(initial.status, initial.stderr).toBe(0);
    expect(readFileSync(join(runtime, 'index.html'), 'utf8')).toContain('data-oaiy-agent-bridge');
    const working = snapshot();
    for (const failure of [{ missing: true }, { html: '<body>Incomplete page</body>' }, { collision: true }]) {
      expect(install(failure).status).toBe(1);
      expect(snapshot()).toEqual(working);
      expect(readdirSync(scratch).filter(name => name.startsWith('.softn-install-'))).toEqual([]);
    }
    const replacement = install({ source: 'console.log(2)', separator: '\\' });
    expect(replacement.status, replacement.stderr).toBe(0);
    expect(readFileSync(join(runtime, asset), 'utf8')).toBe('console.log(2)');

    // A bridge update reuses the cached runtime when the archive is unavailable.
    const stamp = JSON.parse(readFileSync(join(runtime, 'SOURCE.json'), 'utf8'));
    writeFileSync(join(runtime, 'bot-bridge.js'), 'old bridge');
    const ensure = spawnSync(process.execPath, [script, '--ensure'], { encoding: 'utf8',
      env: { ...process.env, SOFTN_RELEASE_DIR: join(scratch, 'offline'), SOFTN_ZIP_SHA256: stamp.zip_sha256 } });
    expect(ensure.status, ensure.stderr).toBe(0);
    expect(snapshot()['bot-bridge.js']).toBe(working['bot-bridge.js']);
  } finally {
    rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  }
});

it('expands softn-release.json formatVersion 2 copies into hosted-runtime and rejects missing copy sources', () => {
  const app = process.cwd();
  const scratch = mkdtempSync(join(app, '.softn-fetch-copies-test-'));
  try {
    cpSync(join(app, 'scripts'), join(scratch, 'scripts'), { recursive: true });
    const script = join(scratch, 'scripts', 'fetch-softn.mjs');
    const release = readFileSync(script, 'utf8').match(/const RELEASE = '(v[\d.]+)'/)[1];
    const sha = bytes => createHash('sha256').update(bytes).digest('hex');
    const runtime = join(scratch, 'public', 'softn');

    function installV2({ includeCopySource = true } = {}) {
      const html = '<html><head></head></html>';
      const sharedWasm = 'fake-torch-wasm-bytes';
      const manifest = {
        files: {
          'index.html': sha(html),
          'assets/core-runtime/zipp_torch.wasm': sha(sharedWasm),
        },
      };
      const releaseMeta = {
        formatVersion: 2,
        copies: {
          'hosted-runtime/assets/core-runtime/zipp_torch.wasm': 'zipp-torch/zipp_torch.wasm',
          'studio/assets/ignored.wasm': 'zipp-torch/zipp_torch.wasm',
        },
      };
      const entries = {
        'softn-release.json': strToU8(JSON.stringify(releaseMeta)),
        'hosted-runtime/index.html': strToU8(html),
        'hosted-runtime/runtime-manifest.json': strToU8(JSON.stringify(manifest)),
        ...(includeCopySource ? { 'zipp-torch/zipp_torch.wasm': strToU8(sharedWasm) } : {}),
      };
      const bytes = zipSync(entries);
      writeFileSync(join(scratch, 'softn-formlogic-runtime-' + release + '.zip'), bytes);
      return spawnSync(process.execPath, [script], {
        encoding: 'utf8',
        env: { ...process.env, SOFTN_RELEASE_DIR: scratch, SOFTN_ZIP_SHA256: sha(bytes) },
      });
    }

    const ok = installV2({ includeCopySource: true });
    expect(ok.status, ok.stderr).toBe(0);
    expect(readFileSync(join(runtime, 'assets/core-runtime/zipp_torch.wasm'), 'utf8')).toBe('fake-torch-wasm-bytes');

    const bad = installV2({ includeCopySource: false });
    expect(bad.status).toBe(1);
    expect(bad.stderr).toContain('references missing source');
    expect(readFileSync(join(runtime, 'assets/core-runtime/zipp_torch.wasm'), 'utf8')).toBe('fake-torch-wasm-bytes');
  } finally {
    rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  }
});

it('embeds Ed25519-verified ZIPP runtime extensions into container-runtime/extensions, rejects bad signatures, and supports --core-only', () => {
  const app = process.cwd();
  const scratch = mkdtempSync(join(app, '.softn-fetch-ext-test-'));
  try {
    cpSync(join(app, 'scripts'), join(scratch, 'scripts'), { recursive: true });
    const script = join(scratch, 'scripts', 'fetch-softn.mjs');
    const release = readFileSync(script, 'utf8').match(/const RELEASE = '(v[\d.]+)'/)[1];
    const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
    const runtime = join(scratch, 'public', 'softn');

    // Generate an ephemeral Ed25519 signing keypair and a minimal signed zipp-flash pack.
    const { publicKey, privateKey } = generateKeyPairSync('ed25519');
    const rawPub = publicKey.export({ format: 'der', type: 'spki' }).subarray(-32);
    const pubB64Url = rawPub.toString('base64url');

    const adapterBytes = Buffer.from('export function createRuntimeAdapter() { return { id: "zipp-flash", apiVersion: 1 }; }\n');
    const licenseBytes = Buffer.from('LicenseRef-ZIPP-Runtime-Proprietary v1.0 test\n');
    const noticesBytes = Buffer.from('Third-party notices test\n');
    const manifestObj = {
      manifestSchemaVersion: 1,
      runtimeId: 'zipp-flash',
      displayName: 'ZIPP Flash Test',
      runtimeVersion: '0.0.3',
      adapterApiVersion: 1,
      entry: 'adapter.js',
      supportedInputKinds: ['swf', 'zbc'],
      capabilities: { supported: [], defaultGranted: [] },
      license: 'LicenseRef-ZIPP-Runtime-Proprietary',
      licenseVersion: '1.0',
      licenseSha256: sha(licenseBytes),
      licensing: {
        nonCommercialDevelopment: true,
        permittedDevelopmentHosts: ['softn', 'oaiy'],
        commercialLicenseRequired: true,
        commercialLicensingUrl: 'https://formlogic.com',
        redistributionRequiresPermission: true,
        sourceAvailable: false,
      },
      files: [
        { path: 'adapter.js', bytes: adapterBytes.length, sha256: sha(adapterBytes) },
        { path: 'LICENSE.txt', bytes: licenseBytes.length, sha256: sha(licenseBytes) },
        { path: 'THIRD-PARTY-NOTICES.txt', bytes: noticesBytes.length, sha256: sha(noticesBytes) },
      ],
    };
    const manifestBytes = Buffer.from(`${JSON.stringify(manifestObj, null, 2)}\n`);
    const packZip = Buffer.from(
      zipSync({
        'runtime-manifest.json': manifestBytes,
        'adapter.js': adapterBytes,
        'LICENSE.txt': licenseBytes,
        'THIRD-PARTY-NOTICES.txt': noticesBytes,
      }),
    );
    const sumsBytes = Buffer.from(`${sha(packZip)}  zipp-flash-0.0.3.zip\n`);
    const sigEnvelope = {
      formatVersion: 1,
      algorithm: 'Ed25519',
      keyId: 'test-release-key-1',
      encoding: 'base64url-nopad',
      payloadSha256: sha(manifestBytes),
      signedAt: '2026-12-09T00:00:00Z',
      signature: sign(null, manifestBytes, privateKey).toString('base64url'),
    };

    const extCache = join(scratch, 'ext-cache');
    mkdirSync(join(extCache, 'flash-v0.0.3'), { recursive: true });
    writeFileSync(join(extCache, 'flash-v0.0.3', 'zipp-flash-0.0.3.zip'), packZip);
    writeFileSync(join(extCache, 'flash-v0.0.3', 'SHA256SUMS'), sumsBytes);
    const sigPath = join(extCache, 'flash-v0.0.3', 'runtime-manifest.sig');
    writeFileSync(sigPath, JSON.stringify(sigEnvelope, null, 2));

    const lockPath = join(scratch, 'test-extensions.lock.json');
    writeFileSync(
      lockPath,
      JSON.stringify({
        lockVersion: 1,
        registry: { repository: 'https://github.com/f2i-com/zipp-extensions' },
        trustedKeys: [{ keyId: 'test-release-key-1', algorithm: 'Ed25519', publicKeyBase64Url: pubB64Url, status: 'active' }],
        runtimes: {
          'zipp-flash': {
            enabled: true,
            version: '0.0.3',
            adapterApiVersion: 1,
            tag: 'flash-v0.0.3',
            archiveFile: 'zipp-flash-0.0.3.zip',
            archiveBytes: packZip.length,
            archiveSha256: sha(packZip),
            manifestSha256: sha(manifestBytes),
            sumsSha256: sha(sumsBytes),
            signatureKeyId: sigEnvelope.keyId,
            licenseVersion: manifestObj.licenseVersion,
            licenseSha256: sha(licenseBytes),
          },
        },
      }),
    );

    const html = '<html><head></head></html>';
    const workerJs = '// container worker';
    const rtManifest = {
      files: {
        'index.html': sha(html),
        'assets/container-runtime/deadbeef0123/container-worker.js': sha(workerJs),
      },
    };
    const softnZip = zipSync({
      'hosted-runtime/index.html': strToU8(html),
      'hosted-runtime/assets/container-runtime/deadbeef0123/container-worker.js': strToU8(workerJs),
      'hosted-runtime/runtime-manifest.json': strToU8(JSON.stringify(rtManifest)),
    });
    writeFileSync(join(scratch, `softn-formlogic-runtime-${release}.zip`), softnZip);

    const env = {
      ...process.env,
      SOFTN_RELEASE_DIR: scratch,
      SOFTN_ZIP_SHA256: sha(softnZip),
      SOFTN_EXTENSIONS_DIR: extCache,
      SOFTN_EXTENSIONS_LOCK: lockPath,
      SOFTN_EXTENSIONS_OFFLINE: '1',
    };

    const ok = spawnSync(process.execPath, [script], { encoding: 'utf8', env });
    expect(ok.status, ok.stderr).toBe(0);
    const extRoot = join(runtime, 'assets', 'container-runtime', 'deadbeef0123', 'extensions');
    expect(existsSync(join(extRoot, 'catalogue.json'))).toBe(true);
    expect(existsSync(join(extRoot, 'LICENSE-RUNTIMES.txt'))).toBe(true);
    expect(existsSync(join(extRoot, 'zipp-flash', '0.0.3', 'adapter.js'))).toBe(true);
    const stamp = JSON.parse(readFileSync(join(runtime, 'SOURCE.json'), 'utf8'));
    expect(stamp.extensions?.count).toBe(1);
    expect(stamp.extensions?.runtimes?.['zipp-flash']?.signed).toBe(true);

    // A changed signing or licence policy must invalidate --ensure even if the pack bytes are unchanged.
    const original = readFileSync(lockPath, 'utf8');
    const expectPolicyFailure = (lock, reason) => {
      writeFileSync(lockPath, JSON.stringify(lock));
      const result = spawnSync(process.execPath, [script, '--ensure'], { encoding: 'utf8', env });
      expect(result.status, result.stderr).toBe(1);
      expect(result.stderr).toContain(reason);
      expect(JSON.parse(readFileSync(join(runtime, 'SOURCE.json'), 'utf8'))).toEqual(stamp);
    };
    const wrongKey = JSON.parse(original);
    wrongKey.runtimes['zipp-flash'].signatureKeyId = 'another-key';
    expectPolicyFailure(wrongKey, 'signatureKeyId');
    const wrongLicense = JSON.parse(original);
    wrongLicense.runtimes['zipp-flash'].licenseVersion = '9.9';
    expectPolicyFailure(wrongLicense, 'licenseVersion');

    // Pinning a signer requires its signature even when no active keys were supplied.
    rmSync(sigPath);
    expectPolicyFailure({ ...JSON.parse(original), trustedKeys: [] }, 'runtime-manifest.sig required but missing');
    writeFileSync(lockPath, original);

    // An unchanged installation must still work offline without the original signature file.
    const current = spawnSync(process.execPath, [script, '--ensure'], { encoding: 'utf8', env });
    expect(current.status, current.stderr).toBe(0);

    // A modified catalogue must trigger verification even with the original policy.
    const cataloguePath = join(extRoot, 'catalogue.json');
    const catalogue = readFileSync(cataloguePath, 'utf8');
    writeFileSync(cataloguePath, catalogue + '\n');
    expectPolicyFailure(JSON.parse(original), 'runtime-manifest.sig required but missing');
    writeFileSync(cataloguePath, catalogue);

    // Tampering with the signature blocks a fresh install and preserves the working runtime.
    writeFileSync(sigPath, JSON.stringify({ ...sigEnvelope, signature: Buffer.alloc(64, 0xaa).toString('base64url') }));
    const badSig = spawnSync(process.execPath, [script], { encoding: 'utf8', env });
    expect(badSig.status).toBe(1);
    expect(badSig.stderr).toContain('Ed25519 signature mismatch');
    expect(existsSync(join(extRoot, 'catalogue.json'))).toBe(true);

    // --core-only --ensure strips proprietary extensions and returns to Apache-2.0 core.
    const core = spawnSync(process.execPath, [script, '--ensure', '--core-only'], { encoding: 'utf8', env });
    expect(core.status, core.stderr).toBe(0);
    expect(existsSync(extRoot)).toBe(false);
    const coreStamp = JSON.parse(readFileSync(join(runtime, 'SOURCE.json'), 'utf8'));
    expect(coreStamp.extensions).toBeUndefined();
  } finally {
    rmSync(scratch, { recursive: true, force: true, maxRetries: 10, retryDelay: 50 });
  }
});
