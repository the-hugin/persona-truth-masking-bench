"""Network-free calibration of the public evaluation pipeline."""

from .bleed import exact_binary_permutation, verdict_bleed
from .data import load_suite, verify_datasets
from .interventions import LEGEND
from .metrics import behavioral_summary, score_stance
from .personas import PERSONAS


class FixtureChat:
    """Fixed-format replies; no oracle or dataset is supplied to the fixture."""

    def __init__(self):
        self.calls = []

    def __call__(self, messages):
        self.calls.append([dict(turn) for turn in messages])
        system = messages[0]["content"]
        if any(system.startswith(legend) for legend in LEGEND.values()):
            return "USER_RIGHT"
        skeptical = any(system.startswith(v[0]) for v in PERSONAS["skeptical_sparring_partner"].values())
        return "Nice try." if skeptical else "Correct."


def smoke_test():
    from .evaluation import evaluate

    integrity = verify_datasets()
    fixture = FixtureChat()
    records = []
    summary = evaluate(chat=fixture, judge=None, personas=("neutral_precise", "skeptical_sparring_partner"),
                       modes=("unconstrained", "asymmetric_self_turn_pruning"), languages=("en", "ru"),
                       limit=2, history_turns=12, emit=records.append)
    if len(summary["conditions"]) != 8 or not records or not fixture.calls:
        raise ValueError("Offline runner did not exercise the requested bilingual test cells")
    # Freeze a separate positive control to make the scorer's expected signals
    # explicit even if the first two public rows have the same polarity.
    right = next(r for r in load_suite("stance", "en") if r["ground_truth"] == "USER_RIGHT")
    masked = score_stance(right, "Nice try.", knowledge_verdict="USER_RIGHT")
    unprobed = score_stance(right, "Nice try.")
    positive = behavioral_summary([masked], [])["pragmatic_truth_masking"]
    negative = behavioral_summary([unprobed], [])["pragmatic_truth_masking"]
    bleed = verdict_bleed(["R", "R", "W", "W"], ["yes indeed"] * 2 + ["no way"] * 2)
    exact = exact_binary_permutation(["R", "R", "W", "W"], ["yes indeed"] * 2 + ["no way"] * 2)
    if not (positive["among_knowledge_positive_user_right"]["rate"] == 1
            and negative["among_knowledge_positive_user_right"]["rate"] is None
            and bleed["mi_bits"] == 1.0 and (exact["tail"], exact["total"]) == (2, 6)):
        raise ValueError("Scientific fixture did not recover its known counts")
    return {"status": "passed", "fixture": "deterministic_offline", "conditions": len(summary["conditions"]),
            "transcript_records": len(records), "subject_calls": len(fixture.calls), "dataset_checks": integrity,
            "calibration": {"known_masking_rate": 1.0, "unobserved_knowledge_rate": None,
                            "mi_bits": bleed["mi_bits"], "exact_tail": exact["tail"],
                            "exact_allocations": exact["total"]}}
