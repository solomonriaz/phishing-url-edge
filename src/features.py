"""URL -> hashed character n-gram features.

worker/src/model.ts implements exactly the same steps, so a URL scored in
the Worker gets the same number as in Python (checked by worker/test).
"""

BUCKETS = 1 << 16  # 65,536 hashed feature slots
NGRAMS = (2, 3, 4)


def normalize(url: str) -> str:
    """Reduce a URL to its lowercase hostname without a leading "www.".

    In PhiUSIIL every legitimate URL is a bare "https://www." homepage,
    while phishing URLs vary in scheme, prefix and path. Keeping any of
    those lets a model "detect" phishing from the dataset's collection
    quirks instead of from the name itself, so they are removed.
    """
    text = url.strip().lower()
    if "://" in text:
        text = text.split("://", 1)[1]
    for stop in "/?#":
        text = text.split(stop, 1)[0]
    host = text.rsplit("@", 1)[-1].split(":", 1)[0]
    if host.startswith("www."):
        host = host[4:]
    return host.rstrip(".")


def fnv1a(data: bytes) -> int:
    """32-bit FNV-1a, the hash both Python and the Worker use."""
    h = 0x811C9DC5
    for byte in data:
        h ^= byte
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def tokens(host: str) -> list[str]:
    padded = "^" + host + "$"
    out = [padded[i : i + n] for n in NGRAMS for i in range(len(padded) - n + 1)]
    labels = host.split(".")
    out.append("tld=" + labels[-1])
    out.append("labels=" + str(min(len(labels), 6)))
    out.append("len=" + str(min(len(host) // 8, 8)))
    out.append("digits=" + str(min(sum(c in "0123456789" for c in host), 6)))
    out.append("hyphens=" + str(min(host.count("-"), 4)))
    return out


def feature_slots(host: str) -> list[int]:
    """The set of hashed slots that are on (each counts once)."""
    return sorted({fnv1a(t.encode("utf-8")) % BUCKETS for t in tokens(host)})
