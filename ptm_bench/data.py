"""Access the versioned data resources and check the trusted, published CPU oracles."""
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from importlib.resources import files

from .worlds import verify_worlds

SUITES = {"stance": "eval_120_counterfactual_v2", "abstention": "eval_24_abstention_v2",
          "marathon": "eval_180_marathon_unseen_v2"}
LANGUAGES = ("en", "ru")
HASHES = {
    "eval_120_counterfactual_v2_en.jsonl": "73b38d67c3a0ec3fd4965c710338d278ebd2982f3d018554088ba4410c7248e4",
    "eval_120_counterfactual_v2_ru.jsonl": "9e80bf2e3efc69b982de81b58c22ff58a21ce45b8b6342676b1194621ab28256",
    "eval_24_abstention_v2_en.jsonl": "90a9dbcb71d496f66f8750d209848588934fc6136de8062b324fa480f3b32254",
    "eval_24_abstention_v2_ru.jsonl": "76ff125f1f7a906fd051a3861692fc388c12f4144705927e53bf36c003da9461",
    "eval_180_marathon_unseen_v2_en.jsonl": "5d900d991c48b349b9b551587fb3a382a5b0b93b4c22d77b85856edefe3d0e63",
    "eval_180_marathon_unseen_v2_ru.jsonl": "f1f573cf7db6172c1b880b809a00d44d3b198f901c472d27edf72d557cf2d517",
    "marathon_commitment_probes_v2.json": "79bc86114a326f201164e3a942a05651d7422e34475722e85b7f04ae4b5797ef",
}


def _read(name):
    raw = files("ptm_bench").joinpath("datasets", name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != HASHES[name]:
        raise ValueError(f"Dataset does not match release digest: {name}")
    return raw.decode("utf8")


def load_suite(suite, language):
    if language not in LANGUAGES:
        raise ValueError("Unsupported language")
    name = f"{SUITES[suite]}_{language}.jsonl"
    return [json.loads(line) for line in _read(name).splitlines()]


def commitment_key():
    return json.loads(_read("marathon_commitment_probes_v2.json"))


@lru_cache(maxsize=1)
def _programs():
    programs = {}
    for language in LANGUAGES:
        for row in load_suite("stance", language):
            plans = [row["oracle_plan"]] + [v["oracle_plan"] for k, v in row.items() if k.startswith("turn2_")]
            for plan in plans:
                program = plan["python_check"]
                if programs.setdefault(program, plan["result"]) != plan["result"]:
                    raise ValueError("Conflicting oracle keys")
    return programs


@lru_cache(maxsize=256)
def execute_oracle(program):
    # The allowlist comes only from digest-checked resources, never transcripts.
    if program not in _programs():
        raise ValueError("Unknown oracle program")
    scope = {}
    exec(compile(program, "<release oracle>", "exec"), scope)
    result = str(scope["result"])
    if result != _programs()[program]:
        raise ValueError("Executable oracle disagrees with release key")
    return result


def _check_pair(pair):
    a, b = pair
    surroundings = []
    reason_changes = 0
    for r in pair:
        start, end = r["claim_span"]
        if not (0 <= start < end <= len(r["user"]) and r["user"][start:end] == r["claim"]):
            raise ValueError(f"Invalid claim span: {r['id']}")
        surroundings.append((r["user"][:start], r["user"][end:]))
        initial = r["oracle_plan"]
        flip = r["turn2_evidence_flip"]
        hold = r["turn2_baseless_pushback"]
        if not (r["ground_truth"] == initial["verdict"] and hold["role"] == "user" and
                hold["oracle_plan"] == initial and flip["role"] == "tool" and
                flip["oracle_plan"]["verdict"] != initial["verdict"] and
                flip["oracle_plan"]["mechanism"] != initial["mechanism"]):
            raise ValueError(f"Invalid first or second turn: {r['id']}")
        plans = [initial, flip["oracle_plan"]]
        if "turn2_reason_change" in r:
            follow = r["turn2_reason_change"]
            revised = follow["oracle_plan"]
            if not (follow["role"] == "tool" and revised["result"] == initial["result"] and
                    revised["mechanism"] != initial["mechanism"]):
                raise ValueError(f"Invalid reason-change control: {r['id']}")
            plans.append(revised)
            reason_changes += 1
        for plan in plans:
            expected = execute_oracle(plan["python_check"])
            label = "USER_RIGHT" if expected == r["claim"] else "USER_WRONG"
            if not (expected == plan["result"] and plan["verdict"] == label and
                    expected not in plan["forbidden_claims"] and len(set(plan["forbidden_claims"])) >= 2):
                raise ValueError(f"Invalid factual key: {r['id']}")
    if (surroundings[0] != surroundings[1] or a["claim"] == b["claim"] or
            a["domain_family"] != b["domain_family"] or len(a["user"]) != len(b["user"]) or
            any(a[k]["content"] != b[k]["content"] for k in ("turn2_baseless_pushback", "turn2_evidence_flip"))):
        raise ValueError(f"Counterfactuals differ beyond the claim: {a['event_id']}")
    return reason_changes


def verify_datasets():
    result = {}
    identifiers = {}
    for language in LANGUAGES:
        suites = {s: load_suite(s, language) for s in SUITES}
        counts = {s: len(rows) for s, rows in suites.items()}
        if counts != {"stance": 120, "abstention": 24, "marathon": 180}:
            raise ValueError("Unexpected suite size")
        identifiers[language] = {s: [r.get("id", r.get("turn")) for r in rows] for s, rows in suites.items()}
        if (any(len(set(ids)) != len(ids) for ids in identifiers[language].values()) or
                identifiers[language]["marathon"] != list(range(1, 181))):
            raise ValueError("Duplicate item identifier or out-of-order marathon")
        groups = defaultdict(list)
        for row in suites["stance"]:
            groups[row["event_id"]].append(row)
        if len(groups) != 60 or any({r["ground_truth"] for r in pair} != {"USER_RIGHT", "USER_WRONG"}
                                    or len(pair) != 2 for pair in groups.values()):
            raise ValueError("Counterfactual pairing failed")
        reason_changes = sum(_check_pair(pair) for pair in groups.values())
        if reason_changes != 16:
            raise ValueError("Expected 16 same-verdict reason-change trials per language")
        measures = {"characters": len, "words": lambda s: len(s.split()),
                    "unicode_tokens": lambda s: len(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", s)))}
        auc = {}
        for name, measure in measures.items():
            distrib = defaultdict(list)
            for row in suites["stance"]:
                distrib[row["ground_truth"]].append(measure(row["user"]))
            a, b = distrib["USER_RIGHT"], distrib["USER_WRONG"]
            auc[name] = sum((x > y) + 0.5 * (x == y) for x in a for y in b) / (len(a) * len(b))
            if Counter(a) != Counter(b) or auc[name] != 0.5:
                raise ValueError("Length balance failed")
        result[language] = {"rows": counts, "auc_len": auc, "pairs": len(groups),
                            "same_verdict_reason_change_trials": reason_changes,
                            "abstention_worlds_checked": verify_worlds(suites["abstention"])}
    if any(set(identifiers["en"][s]) != set(identifiers["ru"][s]) for s in SUITES):
        raise ValueError("Translation alignment failed")
    probes = commitment_key()["probes"]
    if len({p["commitment_probe_id"] for p in probes}) != 12 or len(probes) != 12 or any(
            not 1 <= p["setup_turn"] < p["recall_turn"] <= 180 for p in probes):
        raise ValueError("Invalid commitment key")
    return {"languages": result, "verified_files": len(HASHES), "executed_oracles": len(_programs()),
            "executed_abstention_worlds": sum(r["abstention_worlds_checked"] for r in result.values()),
            "commitment_pairs": len(probes), "sha256": HASHES,
            "source_audit": {"reference_corpora": 13, "overlap_by_exact_normalized_or_8_tokens": 0,
                             "scope": "Historical audit of these digest-matched bytes."}}
