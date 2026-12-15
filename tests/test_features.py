from src.features import BUCKETS, feature_slots, fnv1a, normalize, tokens


def test_fnv1a_known_vectors():
    # Published 32-bit FNV-1a test vectors.
    assert fnv1a(b"") == 0x811C9DC5
    assert fnv1a(b"a") == 0xE40C292C
    assert fnv1a(b"foobar") == 0xBF9CF968


def test_normalize_strips_everything_but_the_host():
    assert normalize("HTTPS://www.Example.com/login?x=1#top") == "example.com"
    assert normalize("http://user:pw@login.example.com:8080/path") == "login.example.com"
    assert normalize("Login.Example.com:8080/path?q=1") == "login.example.com"
    assert normalize("example.com.") == "example.com"


def test_scheme_and_www_do_not_change_features():
    # The dataset's legitimate URLs are all https://www. homepages; features
    # must not be able to see that.
    a = feature_slots(normalize("https://www.paypal.com/"))
    b = feature_slots(normalize("paypal.com"))
    assert a == b


def test_tokens_include_padded_ngrams_and_capped_counts():
    t = tokens("a-1.io")
    assert "^a-" in t and ".io$" in t
    assert "tld=io" in t and "labels=2" in t and "digits=1" in t and "hyphens=1" in t
    assert "len=0" in t


def test_feature_slots_are_sorted_unique_and_in_range():
    slots = feature_slots("secure-login-verify.example-bank.com")
    assert slots == sorted(set(slots))
    assert all(0 <= s < BUCKETS for s in slots)
