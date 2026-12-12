// The Worker must give the same score as the Python model it was exported
// from. fixture.json holds 500 held-out URLs with train.py's scores.
// Run: node --test worker/test/parity.test.mjs
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { score } from '../src/model.ts';

const fixture = JSON.parse(readFileSync(new URL('./fixture.json', import.meta.url)));

test('Worker scores match train.py on 500 held-out URLs', () => {
  let worst = 0;
  for (const { url, score: expected } of fixture) {
    worst = Math.max(worst, Math.abs(score(url).score - expected));
  }
  assert.ok(worst < 1e-6, `largest difference ${worst}`);
});

test('a bare URL with no scheme still parses', () => {
  assert.equal(score('Login.Example.com:8080/path?q=1').host, 'login.example.com');
});
