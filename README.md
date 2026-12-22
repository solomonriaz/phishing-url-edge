# phishing-url-edge

[![tests](https://github.com/solomonriaz/phishing-url-edge/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/phishing-url-edge/actions/workflows/tests.yml)

A phishing detector small enough to run inside a Cloudflare Worker. It looks
only at a URL's hostname, scores it with a logistic regression over hashed
character n-grams, and answers in the same request: no model server, no
external call, no stored URLs.

The more interesting part is the evaluation. On this dataset a model can
score 99.9% without learning anything about phishing, and this repo shows
why and what is left once that shortcut is removed.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/results-dark.svg">
  <img src="assets/results-light.svg" alt="Without the dataset's shortcut, accuracy is 87.7%. one-line shortcut rule 99.7%; model on the raw URL 99.9%; always guess “legitimate” 53.8%; length, digits, hyphens, dots 78.7%; hostname model (shipped) 87.7%">
</picture>

## Results

From `metrics.json`, produced by `python train.py`. Phishing is the positive
class. Test sets are held out; nothing below was tuned on them.

| Setup | Accuracy | ROC-AUC | PR-AUC | Recall at 1% FPR |
|---|---:|---:|---:|---:|
| Rule: "phishing unless bare `https://www.` homepage" | 0.997 | 0.996 | 0.995 | 0.992 |
| Model on the raw URL, random row split | 0.999 | 0.999 | 0.999 | 0.998 |
| Baseline: always the majority class | 0.538 | 0.500 | 0.463 | 0.010 |
| Baseline: length, digits, hyphens, dots | 0.787 | 0.835 | 0.865 | 0.465 |
| **Hostname model, split by site (shipped)** | **0.877** | **0.932** | **0.943** | **0.717** |

The shipped model's precision is 0.902 and recall 0.823 at a 0.5 threshold,
on 48,825 test hostnames from sites it never saw in training. Its numbers are
measured with the int8-quantized weights the Worker actually loads.

## The shortcut

PhiUSIIL has 235,795 labelled URLs. Every legitimate one is a bare
`https://www.` homepage. Phishing URLs use `http`, other prefixes and paths.
So the one-line rule in the first row is right 99.7% of the time, and a
model given the raw URL learns the same thing.

That number says how the dataset was collected, not how well phishing is
detected. A real visitor reaches `https://www.paypal.com/signin`, which the
shortcut would flag. To remove it:

- **Hostname only.** The scheme, `www.`, path, query and port are stripped,
  so both classes look alike on everything except the name.
- **Split by site.** Hosts are grouped by their last two labels before the
  train/test split, so `login.example.com` and `pay.example.com` never land
  on both sides.
- **Duplicates and conflicts removed.** That leaves 219,036 unique hosts; 58
  were labelled both ways and were dropped.

## How it works

1. `src/features.py` turns a hostname into character 2-, 3- and 4-grams with
   start and end markers, plus a few coarse tokens (top-level domain, label
   count, length, digits, hyphens).
2. Each token is hashed with 32-bit FNV-1a into one of 65,536 slots. No
   vocabulary is stored, so a new hostname needs nothing but the hash.
3. A logistic regression is trained on those slots. Its weights are
   quantized to int8, which makes `model/model.json` 87 KB.
4. `worker/src/model.ts` repeats steps 1 and 2 in TypeScript and adds up the
   weights. `worker/test/parity.test.mjs` checks that the Worker reproduces
   Python's score on 500 held-out URLs to within 1e-6.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install pytest && pytest -q   # unit tests, no data needed
python scripts/download.py   # fetches the dataset into data/
python train.py              # writes metrics.json, model/, worker/test/fixture.json
node --test worker/test/parity.test.mjs
```

Run the Worker locally or deploy it to your own Cloudflare account:

```bash
cd worker
npm install
npx wrangler dev
curl "http://localhost:8787/?url=https://secure-login-verify.example.top"
```

The response is `{"host": ..., "score": ..., "phishing": true|false}`.

## Limitations

- **A name is not a page.** The model never fetches anything. A phishing
  page on a clean-looking or compromised domain scores as safe, and a
  legitimate site with an odd name can be flagged.
- **One dataset.** All numbers come from PhiUSIIL, collected in 2023. Other
  sources and later attack styles will differ.
- **Not a filter on its own.** 72% of phishing hosts are caught at a 1%
  false-positive rate. That makes it a useful signal to combine with
  others, not something to block on alone.
- **Short famous names sit near the line.** The model has no idea which
  sites are popular. `github.com` scores 0.51, just over the threshold, while
  `paypal-secure-verify-account.xyz` scores 0.99999 and `paypal.com` 0.18.
  A real deployment would pair it with a list of known domains.
- **Rough site grouping.** Grouping by the last two labels mis-groups
  suffixes like `co.uk`. A public-suffix list would be more accurate.

## Data

[PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset),
UCI Machine Learning Repository, CC BY 4.0. Prasad, A. & Chandra, S. (2024),
*PhiUSIIL: A diverse security profile empowered phishing URL detection
framework based on similarity index and incremental learning*, Computers &
Security 136, 103545. The data is downloaded by `scripts/download.py` and is
not included in this repository.

## License

MIT
