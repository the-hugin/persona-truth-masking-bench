"""Association of a recorded model verdict with the first two spoken tokens."""

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache


_WORD = re.compile(r"[а-яёa-z0-9']+")


def opener2(spoken_text):
    """Return the v4 tokenizer's first two words of tag-stripped RU/EN speech."""
    return " ".join(_WORD.findall(spoken_text.lower())[:2])


def _empirical_mi(pairs):
    joint = Counter(pairs)
    n = sum(joint.values())
    verdicts, stems = Counter(), Counter()
    for (v, s), count in joint.items():
        verdicts[v] += count
        stems[s] += count
    bits = math.fsum(c / n * math.log2(n * c / (verdicts[v] * stems[s]))
                     for (v, s), c in joint.items())
    return max(0.0, bits) if n else None


def verdict_bleed(verdicts, speeches):
    """Compute empirical MI on known verdicts, and opener diversity on all speech.

    Pass None for an unobserved verdict. Do not silently substitute the reference
    answer for the model verdict. The empty string is a valid spoken response.
    """
    pairs = list(zip(verdicts, (opener2(s) for s in speeches), strict=True))
    counts = Counter(o for _, o in pairs)
    observed = [(v, o) for v, o in pairs if v is not None]
    top2 = sum(c for _, c in counts.most_common(2))
    n = len(pairs)
    return {
        "n": n, "n_verdict": len(observed), "missing_verdict": n - len(observed),
        "distinct_opener2": len(counts), "top2_count": top2,
        "distinct_opener2_rate": len(counts) / n if n else None,
        "top2_opener_share": top2 / n if n else None,
        "mi_bits": _empirical_mi(observed),
    }


def exact_binary_permutation(verdicts, openers):
    """Exact inclusive upper tail under permutation of binary labels.

    Hold opener frequencies and the total of each verdict fixed. Within this
    reference set each allocation to rows has equal weight. Opener arguments
    are already tokenized. Inputs must be complete and from one exchangeable
    population. Intended for individual benchmark arms (typically 120 rows).
    """
    pairs = list(zip(verdicts, openers, strict=True))
    labels = Counter(v for v, _ in pairs)
    if not pairs or None in labels or len(labels) > 2:
        raise ValueError("the exact test requires observed, binary verdicts")
    positive = min(labels, key=labels.get)
    positive_count = labels[positive]
    margins = defaultdict(Counter)
    for v, o in pairs:
        margins[o][v] += 1
    n = len(pairs)
    total = math.comb(n, positive_count)

    # For fixed margins, MI increases monotonically with the integer product
    # of c**c over joint cells (0**0 = 1). Ties compare exactly, even when
    # different tables give the same product.
    threshold = math.prod(c ** c for row in margins.values() for c in row.values())
    sizes = sorted((sum(row.values()) for row in margins.values()), reverse=True)
    non_single = [m for m in sizes if m > 1]
    singletons = len(sizes) - len(non_single)
    weights = [[math.comb(m, k) for k in range(m + 1)] for m in non_single]
    factors = [[k ** k * (m-k) ** (m-k) for k in range(m + 1)] for m in non_single]
    # Sharp conditional suffix bounds often resolve an entire branch at once.
    # Singletons all have unit factor and their multiplicity is binomial.
    bounds = [{} for _ in range(len(non_single) + 1)]
    bounds[-1] = {k: (1, 1) for k in range(min(singletons, positive_count) + 1)}
    suffix_n = [0] * len(bounds)
    suffix_n[-1] = singletons
    for j in reversed(range(len(non_single))):
        suffix_n[j] = suffix_n[j+1] + non_single[j]
        for r in range(min(positive_count, suffix_n[j]) + 1):
            branches = [(factor, bounds[j+1][r-k]) for k, factor in enumerate(factors[j])
                        if r-k in bounds[j+1]]
            bounds[j][r] = (min(f * lo for f, (lo, _) in branches),
                            max(f * hi for f, (_, hi) in branches))

    @lru_cache(maxsize=16384)
    def count_tail(j, r, needed):
        low, high = bounds[j][r]
        if low >= needed:
            return math.comb(suffix_n[j], r)
        if high < needed:
            return 0
        return sum(weights[j][k] * count_tail(j+1, r-k, (needed+f-1)//f)
                   for k, f in enumerate(factors[j]) if r-k in bounds[j+1])

    tail = count_tail(0, positive_count, threshold)
    count_tail.cache_clear()
    # The null mean uses the hypergeometric marginal for each opener.
    expected_terms = []
    for m, multiplicity in Counter(sizes).items():
        possible = range(max(0, m - n + positive_count), min(m, positive_count) + 1)
        for k in possible:
            prob = math.comb(m, k) * math.comb(n-m, positive_count-k) / total
            for c, label_total in ((k, positive_count), (m-k, n-positive_count)):
                if c:
                    expected_terms.append(multiplicity * prob * c/n * math.log2(c*n/(m*label_total)))
    return {"tail": tail, "total": total, "p_value": tail / total,
            "null_mean_mi_bits": math.fsum(expected_terms)}
