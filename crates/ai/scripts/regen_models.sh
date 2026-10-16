#!/usr/bin/env bash
# Refresh only the models selected in models.upstream.json; preserve other entries.
set -euo pipefail
HERE="$(cd "$(dirname "$0")"/.. && pwd)"

if [[ -n "${TS_PATH:-}" ]]; then
    echo "TS_PATH is no longer supported; use CATALOG_PATH with the pinned pi.dev JSON catalog." >&2
    exit 1
fi

REVISION="$(node -e '
const pin = require(process.argv[1]);
if (!/^sha256-[0-9a-f]{64}$/.test(pin.revision)) throw new Error("Invalid catalog revision");
process.stdout.write(pin.revision);
' "$HERE/models.upstream.json")"
TEMP_DIR="$(mktemp -d "$HERE/src/.models-regeneration.XXXXXX")"
trap 'rm -rf "$TEMP_DIR"' EXIT

if [[ -n "${CATALOG_PATH:-}" ]]; then
    cp -- "$CATALOG_PATH" "$TEMP_DIR/upstream.json"
else
    curl --http1.1 --fail --location --silent --show-error --max-time 60 \
        "https://pi.dev/api/models/revisions/$REVISION?types=chat,image,classifier" \
        -o "$TEMP_DIR/upstream.json"
fi

node --input-type=module - "$HERE" "$TEMP_DIR" <<'JS'
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { readFileSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const [root, temp] = process.argv.slice(2);
const pin = JSON.parse(readFileSync(join(root, 'models.upstream.json'), 'utf8'));
const bytes = readFileSync(join(temp, 'upstream.json'));
assert.equal(`sha256-${createHash('sha256').update(bytes).digest('hex')}`, pin.revision,
    'Catalog checksum differs from the pinned revision');
const upstream = JSON.parse(bytes);
const target = join(root, 'src/models.generated.json');
const catalog = JSON.parse(readFileSync(target, 'utf8'));
assert(catalog && typeof catalog === 'object' && !Array.isArray(catalog),
    'Existing catalog must be a provider-to-model object');
const apis = { anthropic: 'anthropic-messages', openai: 'openai-responses', 'openai-codex': 'openai-codex-responses' };
let selected = 0;
for (const [provider, ids] of Object.entries(pin.models)) {
    assert(apis[provider], `Unsupported selected provider: ${provider}`);
    assert(Array.isArray(ids) && ids.length > 0 && new Set(ids).size === ids.length,
        `Invalid selection: ${provider}`);
    assert(Array.isArray(upstream[provider]), `Missing provider: ${provider}`);
    if (Object.hasOwn(catalog, provider)) {
        const models = catalog[provider];
        assert(models && typeof models === 'object' && !Array.isArray(models),
            `Existing provider must contain a model object: ${provider}`);
    }
    for (const id of ids) {
        const matches = upstream[provider].filter(m => m.type === 'chat' && m.id === id);
        assert.equal(matches.length, 1, `Expected exactly one chat model: ${provider}/${id}`);
        const { type, ...model } = matches[0]; // Rust's existing catalog contains chat models only.
        assert.equal(model.provider, provider);
        assert.equal(model.api, apis[provider]);
        for (const key of ['id', 'name', 'baseUrl']) assert.equal(typeof model[key], 'string', key);
        assert.equal(typeof model.reasoning, 'boolean');
        assert(Array.isArray(model.input) && model.input.every(v => ['text', 'image'].includes(v)));
        for (const key of ['contextWindow', 'maxTokens']) {
            assert(Number.isInteger(model[key]) && model[key] > 0 && model[key] <= 0xffffffff, key);
        }
        for (const key of ['input', 'output', 'cacheRead', 'cacheWrite']) {
            assert(Number.isFinite(model.cost?.[key]) && model.cost[key] >= 0, `cost.${key}`);
        }
        catalog[provider] ??= {};
        catalog[provider][id] = model;
        selected++;
    }
}
assert(selected > 0, 'Empty model selection');
writeFileSync(join(temp, 'models.generated.json'), JSON.stringify(catalog),
    { mode: statSync(target).mode & 0o777 });
console.log(`Validated ${selected} selected models against ${pin.revision}`);
JS

# Rename on the same filesystem only after download, checksum and validation succeed.
mv -- "$TEMP_DIR/models.generated.json" "$HERE/src/models.generated.json"
echo "Updated $HERE/src/models.generated.json"
