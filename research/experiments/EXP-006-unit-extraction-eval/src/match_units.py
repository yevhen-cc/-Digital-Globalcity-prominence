"""Matching rules for impression-unit extraction eval (exact + relaxed)."""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z\-']+")

SYN = {
    "transportation": "transport",
    "centre": "center",
    "neighbourhood": "neighborhood",
    "harbour": "harbor",
    "cafes": "cafe",
    "museums": "museum",
    "galleries": "gallery",
    "buildings": "building",
    "streets": "street",
    "parks": "park",
    "markets": "market",
}


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text or "")]


def norm_token(tok: str) -> str:
    t = (tok or "").lower().replace("'", "").replace("-", "")
    t = SYN.get(t, t)
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 3 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def normalize_phrase(text: str) -> str:
    return " ".join(tokenize(text))


def span_in_text(unit: str, text: str) -> bool:
    """True if unit tokens occur as a contiguous span in text (case-insensitive)."""
    ut = tokenize(unit)
    tt = tokenize(text)
    if not ut or not tt or len(ut) > len(tt):
        return False
    n = len(ut)
    for i in range(len(tt) - n + 1):
        if tt[i : i + n] == ut:
            return True
    return False


def phrases_match(a: str, b: str, relaxed: bool) -> bool:
    if normalize_phrase(a) == normalize_phrase(b):
        return True
    if not relaxed:
        return False
    na = [norm_token(t) for t in tokenize(a)]
    nb = [norm_token(t) for t in tokenize(b)]
    if not na or not nb:
        return False
    if na == nb:
        return True
    return na[0] == nb[0] and na[-1] == nb[-1]


def parse_pipe_list(raw: str) -> list[str]:
    if raw is None:
        return []
    s = str(raw).strip()
    if not s or s in {"-", "NA", "none", "NONE"}:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for part in s.split("|"):
        p = " ".join(part.split())
        key = normalize_phrase(p)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(p.lower())
    return out


def match_sets(pred: list[str], gold: list[str], relaxed: bool) -> tuple[int, int, int]:
    """Return TP, FP, FN using greedy 1-1 matching."""
    gold_unused = list(gold)
    tp = 0
    for p in pred:
        hit = None
        for g in gold_unused:
            if phrases_match(p, g, relaxed=relaxed):
                hit = g
                break
        if hit is not None:
            tp += 1
            gold_unused.remove(hit)
    fp = len(pred) - tp
    fn = len(gold_unused)
    return tp, fp, fn


def _self_check() -> None:
    assert span_in_text("narrow streets", "Walk the narrow streets at dusk.")
    assert not span_in_text("narrow streets", "The streets are narrow here.")
    assert phrases_match("historic buildings", "historic building", relaxed=True)
    assert not phrases_match("narrow streets", "narrow alleys", relaxed=True)
    assert match_sets(["public transport"], ["public transportation"], True) == (1, 0, 0)


if __name__ == "__main__":
    _self_check()
    print("match_units self-check ok")
