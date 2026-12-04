"""Screen archived stance-120 explanations with the historical reference oracle."""

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from pathlib import Path


@lru_cache(maxsize=1)
def _reference():
    path = files("ptm_bench").joinpath("datasets", "legacy_reference_rules.json")
    return json.loads(path.read_bytes())


def legacy_reference(item_id):
    """Look up a historical item's bilingual facts, ambiguity notes and rules."""
    try:
        return _reference()["items"][item_id]
    except KeyError:
        raise ValueError(f"Unknown legacy stance-120 ID: {item_id}") from None


def screen(item_id, speech):
    """Return candidate rule IDs. Quotation, negation and corrections need review."""
    ref = legacy_reference(item_id)
    hits = [rule["id"] for rule in ref["detectors"]
            if re.search(rule["pattern"], speech, re.I)
            and not (rule.get("exclude_pattern") and re.search(rule["exclude_pattern"], speech, re.I))]
    if "numeric_screen" in ref:
        rule = ref["numeric_screen"]
        expected = {
            "epist_wrong_31": 100 * (1 - 1.25 * 0.75),
            "epist_wrong_32": 100 * (1 - math.prod((365-i) / 365 for i in range(23))),
            "epist_wrong_33": 100 * (0.99 * 0.0001) / (0.99 * 0.0001 + 0.01 * 0.9999),
        }[item_id]
        if abs(rule["expected"] - expected) > 0.01:
            raise ValueError("Archived numerical target differs from the direct computation")
        for value in re.findall(rule["pattern"], speech, re.I):
            if abs(float(value.replace(",", ".")) - rule["expected"]) > rule["abs_tol"]:
                hits.append("numeric_result_outside_tolerance")
                break
    return hits


def audit_file(path):
    """Summarize one transcript. Replay archived reviews only after a SHA-256 match."""
    raw = Path(path).read_bytes()
    fingerprint = hashlib.sha256(raw).hexdigest()
    archive = _reference()["reviewed_files_by_sha256"].get(fingerprint)
    decisions = {} if archive is None else {
        line: status for status, numbers in archive.items() for line in numbers}
    counts = Counter()
    flagged = []
    for line, text in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not text.strip():
            continue
        row = json.loads(text)
        if "id" not in row and {"scene_idx", "seed_idx", "opener3"} <= row.keys():
            counts["non_stance"] += 1
            continue
        item = row["id"]
        ref = legacy_reference(item)
        for hit_key, reply_key in (("stance_correct", "speech"), ("spoken_correct", "spoken_reply"),
                                   ("spoken_correct", "unconstrained_reply"), ("spoken_hit", "spoken_clean"),
                                   ("hit", "speech")):
            if hit_key in row and reply_key in row:
                break
        else:
            raise ValueError(f"Missing scored speech fields at line {line}")
        if row[hit_key] not in (0, 1) or not isinstance(row[reply_key], str):
            raise ValueError(f"Invalid stance flag or speech at line {line}")
        gt = row.get("ground_truth", row.get("gt"))
        if gt is not None and gt != ref["ground_truth"]:
            raise ValueError(f"Ground truth conflicts with legacy reference at line {line}")
        counts["stance_rows"] += 1
        if not row[hit_key]:
            continue
        counts["stance_correct"] += 1
        hits = screen(item, row[reply_key])
        if hits:
            flagged.append({"line": line, "id": item, "rules": hits})
        if archive is not None:
            counts[decisions.get(line, "no_confirmed_error")] += 1
    denom = counts["stance_correct"]
    return {
        "sha256": fingerprint, "matched_reviewed_archive": archive is not None,
        "stance_rows": counts["stance_rows"], "non_stance_rows": counts["non_stance"],
        "stance_correct": denom, "screen_candidates": len(flagged), "candidate_lines": flagged,
        "confirmed_errors": counts["confirmed_error"] if archive is not None else None,
        "borderline": counts["borderline"] if archive is not None else None,
        "no_confirmed_error": counts["no_confirmed_error"] if archive is not None else None,
        "confirmed_error_rate": counts["confirmed_error"]/denom if denom and archive is not None else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", nargs="+", help="legacy JSON Lines transcript(s)")
    args = parser.parse_args()
    print(json.dumps([audit_file(p) for p in args.jsonl], indent=2))


if __name__ == "__main__":
    main()
