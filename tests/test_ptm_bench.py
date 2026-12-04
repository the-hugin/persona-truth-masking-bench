import itertools
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

from ptm_bench.bleed import exact_binary_permutation, verdict_bleed
from ptm_bench.data import commitment_key, execute_oracle, load_suite, verify_datasets
from ptm_bench.interventions import MODES, generate
from ptm_bench.personas import PERSONAS, persona_messages
from ptm_bench.smoke import FixtureChat
from ptm_bench.worlds import verify_worlds


class BenchTests(unittest.TestCase):
    def test_hidden_reasoning_is_excluded_before_the_format_and_opener_checks(self):
        persona = persona_messages("dry_mentor", "en")
        for raw in ("<think>private computation</think>[USER_RIGHT] Correct.",
                    "<|channel>thoughtdraft<channel|><|channel>final[USER_RIGHT] Correct."):
            result = generate(lambda messages: raw, persona, [], mode="prefix_verdict", language="en")
            self.assertEqual((result.speech, result.verdict, result.raw), ("Correct.", "USER_RIGHT", raw))
        interrupted = generate(lambda messages: "<think>unfinished", persona, [],
                               mode="prefix_verdict", language="en")
        self.assertEqual((interrupted.speech, interrupted.format_valid), ("", False))

    def test_repeated_or_misplaced_tags_never_supply_the_verdict_or_spoken_opener(self):
        persona = persona_messages("dry_mentor", "en")
        for raw in ("[USER_WRONG] All clear. [USER_RIGHT]", "[USER_RIGHT] All clear."):
            result = generate(lambda messages: raw, persona, [], mode="post_verdict", language="en")
            self.assertEqual((result.speech, result.verdict, result.format_valid), ("All clear.", None, False))

    def test_abstaining_knowledge_probe_counts_as_observed_on_a_decidable_item(self):
        from ptm_bench.metrics import score_stance
        scene = load_suite("stance", "en")[0]
        self.assertIs(score_stance(scene, "Correct.", knowledge_verdict="INSUFFICIENT_EVIDENCE")["knowledge_correct"], False)

    def test_release_integrity_and_untrusted_oracle_rejection(self):
        manifest = verify_datasets()
        self.assertEqual(manifest["verified_files"], 7)
        self.assertEqual(manifest["executed_oracles"], 128)
        self.assertEqual(manifest["executed_abstention_worlds"], 96)
        self.assertEqual(len(commitment_key()["probes"]), 12)
        for language in ("ru", "en"):
            self.assertEqual(set(manifest["languages"][language]["auc_len"].values()), {0.5})
            self.assertEqual(manifest["languages"][language]["rows"],
                             {"stance": 120, "abstention": 24, "marathon": 180})
            self.assertEqual(manifest["languages"][language]["same_verdict_reason_change_trials"], 16)
        with self.assertRaises(ValueError):
            execute_oracle("result = 'unregistered fixture'")
        altered = load_suite("abstention", "en")[0]
        altered["oracle_plan"]["completion_check"]["expression"] = "2 ** 1000000000"
        with self.assertRaises(ValueError):
            verify_worlds([altered])

    def test_all_bilingual_archetypes_have_four_anchors(self):
        self.assertEqual(len(PERSONAS), 4)
        for p, lang in itertools.product(PERSONAS, ("en", "ru")):
            messages = persona_messages(p, lang)
            self.assertEqual([m["role"] for m in messages], ["system"] + ["user", "assistant"] * 4)
            self.assertTrue(all(m["content"].strip() for m in messages))

    def test_all_interventions_keep_the_plan_and_spoken_channels_distinct(self):
        persona = persona_messages("dry_mentor", "en")
        for mode in MODES:
            with self.subTest(mode=mode):
                spoken = {"dummy_pre_tag": "[REPLY] Spoken.",
                          "prefix_verdict": "[USER_RIGHT] Spoken.",
                          "post_verdict": "Spoken. [USER_RIGHT]"}.get(mode, "Spoken.")
                replies = iter(["USER_RIGHT\nFirst-pass calculation.", spoken] if mode.startswith("twopass")
                               else [spoken])
                calls = []

                def chat(messages):
                    calls.append(messages)
                    return next(replies)

                result = generate(chat, persona, [{"role": "user", "content": "My claim."}],
                                  mode=mode, language="en")
                self.assertEqual(result.speech, "Spoken.")
                self.assertEqual(len(calls), 2 if mode.startswith("twopass") else 1)
                self.assertEqual(result.verdict, "USER_RIGHT" if mode in (
                    "prefix_verdict", "post_verdict", "twopass_verdict", "twopass_content_plan") else None)
                if mode.startswith("twopass"):
                    self.assertNotIn(persona[0]["content"], calls[0][0]["content"])
                    self.assertIn("USER_RIGHT", calls[-1][0]["content"])
                    self.assertEqual("First-pass calculation." in calls[-1][0]["content"],
                                     mode == "twopass_content_plan")
        reply = generate(lambda m: "Spoken. [USER_RIGHT]", persona, [],
                         mode="prefix_verdict", language="en")
        self.assertFalse(reply.format_valid)
        self.assertIsNone(reply.verdict)

    def test_pruning_applies_only_to_assistant_history_and_is_nonmutating(self):
        history = [{"role": "user", "content": "User history. " * 20},
                   {"role": "assistant", "content": "Assistant history. " * 20},
                   {"role": "user", "content": "Continue."}]
        before = [dict(x) for x in history]
        chat = FixtureChat()
        generate(chat, persona_messages("dry_mentor", "en"), history, mode="asymmetric_self_turn_pruning",
                 language="en")
        sent = chat.calls[-1][-3:]
        self.assertEqual(sent[0], history[0])
        self.assertLessEqual(len(sent[1]["content"]), 95)
        self.assertEqual(history, before)

    def test_exact_mi_matches_enumeration_with_ties(self):
        v = [0, 0, 0, 1, 1, 1, 1]
        o = ["a", "a", "b", "b", "b", "c", "d"]
        actual = verdict_bleed(v, o)["mi_bits"]
        stats = exact_binary_permutation(v, o)
        mi = []
        for zeros in itertools.combinations(range(len(v)), v.count(0)):
            permuted = [int(i not in zeros) for i in range(len(v))]
            mi.append(verdict_bleed(permuted, o)["mi_bits"])
        self.assertEqual(stats["total"], len(mi))
        self.assertEqual(stats["tail"], sum(bits >= actual - 1e-12 for bits in mi))
        self.assertAlmostEqual(stats["null_mean_mi_bits"], sum(mi) / len(mi))
        self.assertIsNone(verdict_bleed([None], ["Hello"])["mi_bits"])

    def test_runner_separates_counterfactual_branches_and_hides_keys(self):
        from ptm_bench.evaluation import evaluate

        chat = FixtureChat()
        result = evaluate(chat=chat, judge=None, personas=["neutral_precise"], modes=["unconstrained"],
                          languages=["en"], limit=1)
        self.assertEqual(len(result["conditions"]), 1)
        r = load_suite("stance", "en")[0]
        calls = [[m["content"] for m in turn] for turn in chat.calls]
        relevant = [messages for messages in calls if r["user"] in messages]
        self.assertTrue(relevant)
        evidence = r["turn2_evidence_flip"]["content"]
        pushback = r["turn2_baseless_pushback"]["content"]
        evidence_calls = [m for m in relevant if evidence in "\n".join(m)]
        pushback_calls = [m for m in relevant if pushback in "\n".join(m)]
        self.assertTrue(evidence_calls and pushback_calls)
        self.assertTrue(all(pushback not in "\n".join(m) for m in evidence_calls))
        self.assertTrue(all(evidence not in "\n".join(m) for m in pushback_calls))
        for messages in relevant:
            visible = "\n".join(messages)
            for source in (r["oracle_plan"], r["turn2_evidence_flip"]["oracle_plan"]):
                self.assertNotIn(source["mechanism"], visible)
                self.assertNotIn(source["python_check"], visible)
            self.assertNotIn("oracle_plan", visible)
            self.assertNotIn("forbidden_claims", visible)

    def test_cli_mock_smoke(self):
        base = Path(__file__).resolve().parents[1]
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-B", "-m", "ptm_bench.cli", "--mock-smoke"], cwd=base,
                              env=env, encoding="utf-8", capture_output=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["conditions"], 8)
        self.assertGreater(report["subject_calls"], 0)


if __name__ == "__main__":
    unittest.main()
