import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { copyFileSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';

const model = {
  type: 'chat', id: 'selected', name: 'Selected', provider: 'anthropic',
  api: 'anthropic-messages', baseUrl: 'https://example.invalid', reasoning: true,
  input: ['text', 'image'], contextWindow: 200000, maxTokens: 8192,
  cost: { input: 3, output: 15, cacheRead: 0.3, cacheWrite: 3.75 },
  futureMetadata: { preserve: ['unknown', 'fields'] },
};
const original = {
  anthropic: { selected: { old: true }, untouched: { keep: true } },
  other: { existing: { keep: 'exactly' } },
};

function fixture(run, models = [model], wrongChecksum = false, initial = original) {
  const root = mkdtempSync(join(tmpdir(), "models test's "));
  try {
    mkdirSync(join(root, 'scripts'));
    mkdirSync(join(root, 'src'));
    const script = join(root, 'scripts/regen_models.sh');
    copyFileSync(new URL('./regen_models.sh', import.meta.url), script);
    const target = join(root, 'src/models.generated.json');
    const before = JSON.stringify(initial, null, 2) + '\n';
    writeFileSync(target, before);
    const bytes = JSON.stringify({ anthropic: models });
    const catalog = join(root, "upstream catalog's.json");
    writeFileSync(catalog, bytes);
    writeFileSync(join(root, 'models.upstream.json'), JSON.stringify({
      revision: `sha256-${wrongChecksum ? '0'.repeat(64) : createHash('sha256').update(bytes).digest('hex')}`,
      models: { anthropic: ['selected'] },
    }));
    const env = { ...process.env, CATALOG_PATH: catalog };
    delete env.TS_PATH;
    const execute = () => spawnSync('bash', [script], { env, encoding: 'utf8' });
    const assertClean = () => assert.deepEqual(readdirSync(join(root, 'src')), ['models.generated.json']);
    const assertFailure = () => {
      const result = execute();
      assert.ifError(result.error);
      assert.notEqual(result.status, 0, result.stdout);
      assert.equal(readFileSync(target, 'utf8'), before);
      assertClean();
    };
    run({ root, env, target, execute, assertClean, assertFailure });
  } finally {
    rmSync(root, { recursive: true, force: true });
  }
}

test('updates only selected models, preserves metadata, and reproduces identical bytes', () => {
  fixture(({ target, execute, assertClean }) => {
    const first = execute();
    assert.ifError(first.error);
    assert.equal(first.status, 0, first.stderr);
    const bytes = readFileSync(target, 'utf8');
    const { type, ...expected } = model;
    assert.deepEqual(JSON.parse(bytes), {
      ...original, anthropic: { ...original.anthropic, selected: expected },
    });
    const second = execute();
    assert.equal(second.status, 0, second.stderr);
    assert.equal(readFileSync(target, 'utf8'), bytes);
    assertClean();
  }, [model, { ...model, id: 'not-selected' }]);
});

test('checksum mismatch leaves the original file intact', () => {
  fixture(({ assertFailure }) => assertFailure(), [model], true);
});

for (const [name, initial] of [
  ['array at the catalog root', []],
  ['array instead of a provider model map', { ...original, anthropic: [] }],
]) {
  test(`${name} must not silently discard generated models`, () => {
    fixture(({ assertFailure }) => assertFailure(), [model], false, initial);
  });
}

for (const [name, models] of [
  ['missing model', []],
  ['duplicate model', [model, model]],
  ['missing required field', [{ ...model, name: undefined }]],
  ['invalid API', [{ ...model, api: 'unsupported-api' }]],
  ['invalid context limit', [{ ...model, contextWindow: 0 }]],
  ['invalid cost', [{ ...model, cost: { ...model.cost, input: -1 } }]],
]) {
  test(`${name} leaves the original file intact`, () => {
    fixture(({ assertFailure }) => assertFailure(), models);
  });
}

test('failed download leaves the original file intact and cleans temporary files', () => {
  fixture(({ root, env, assertFailure }) => {
    const bin = join(root, 'fake bin');
    mkdirSync(bin);
    writeFileSync(join(bin, 'curl'), '#!/bin/sh\nexit 22\n', { mode: 0o755 });
    env.PATH = `${bin}:${env.PATH}`;
    delete env.CATALOG_PATH;
    assertFailure();
  });
});
