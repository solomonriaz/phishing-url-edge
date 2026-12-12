// The same steps as src/features.py, so a URL scores the same here as in
// Python. worker/test/parity.test.mjs checks 500 URLs against train.py.
import model from '../../model/model.json' with { type: 'json' };

const BUCKETS: number = model.buckets;
const NGRAMS: number[] = model.ngrams;
const weights = Int8Array.from(atob(model.weights_int8_base64), (c) =>
  c.charCodeAt(0),
);
const encoder = new TextEncoder();

export function normalize(url: string): string {
  let text = url.trim().toLowerCase();
  const scheme = text.indexOf('://');
  if (scheme !== -1) text = text.slice(scheme + 3);
  for (const stop of ['/', '?', '#']) {
    const at = text.indexOf(stop);
    if (at !== -1) text = text.slice(0, at);
  }
  let host = text.slice(text.lastIndexOf('@') + 1).split(':')[0];
  if (host.startsWith('www.')) host = host.slice(4);
  return host.replace(/\.+$/, '');
}

function fnv1a(text: string): number {
  let h = 0x811c9dc5;
  for (const byte of encoder.encode(text)) {
    h ^= byte;
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

function tokens(host: string): string[] {
  const padded = '^' + host + '$';
  const out: string[] = [];
  // Python slices by code point; Array.from does the same here.
  const chars = Array.from(padded);
  for (const n of NGRAMS) {
    for (let i = 0; i + n <= chars.length; i++) out.push(chars.slice(i, i + n).join(''));
  }
  const labels = host.split('.');
  const digits = [...host].filter((c) => c >= '0' && c <= '9').length;
  out.push('tld=' + labels[labels.length - 1]);
  out.push('labels=' + Math.min(labels.length, 6));
  out.push('len=' + Math.min(Math.floor(Array.from(host).length / 8), 8));
  out.push('digits=' + Math.min(digits, 6));
  out.push('hyphens=' + Math.min(host.split('-').length - 1, 4));
  return out;
}

/** Probability that the URL's hostname belongs to a phishing site. */
export function score(url: string): { host: string; score: number } {
  const host = normalize(url);
  const slots = new Set(tokens(host).map((t) => fnv1a(t) % BUCKETS));
  let z = model.bias;
  for (const slot of slots) z += weights[slot] * model.scale;
  return { host, score: 1 / (1 + Math.exp(-z)) };
}
