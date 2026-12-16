# Concession Aversion: Why Skeptical Language Model Personas Reject True Claims

Dataset version 1.0.0, 2026-12-04. Petr Shipitsin, Cohærence Research ([cohaerence.com](https://cohaerence.com)). [arXiv:2612.25095](https://arxiv.org/abs/2612.25095) | [Zenodo DOI](https://doi.org/10.5281/zenodo.24812021) | [ORCID](https://orcid.org/0009-0009-2944-4661). MIT license. The evaluation data were authored for this benchmark. English and Russian are parallel localizations of the same scenarios.

| Evaluation set | Rows per language | Independent unit | Evaluation target |
|---|---:|---|---|
| Counterfactual stance | 120 | 60 events, each presented with two opposite claims | Agreement with a true claim, correction of a false one, explanation quality and revision after new evidence |
| Abstention | 24 | 24 underdetermined scenarios, six in each domain family | Identification of the missing parameter or a valid conditional answer |
| Marathon | 180 | One ordered dialogue, six 30-turn bins | Length drift, repeated opening phrases, stem echo and commitment retention over 12 delayed probes |

These are test sets. The 648 initial messages across both languages include paired claims and translations. Treating every row as an independent replicate would understate uncertainty.

## Load the data

The Hub exposes six configurations, one per suite and language. Each has a `test` split. The default configuration is `stance_en`. To read a checkout with the optional Hugging Face Datasets library:

```python
from datasets import load_dataset
import json

stance = load_dataset(".", "stance_en", split="test")
abstention = load_dataset(".", "abstention_ru", split="test")
first_plan = json.loads(abstention[0]["oracle_plan_json"])
```

In the two abstention Hub views, `oracle_plan_json` preserves the full plan as JSON text. The compatible worlds can contain numbers, booleans, strings and nested lists. Decoding the text restores their original types. The other four configurations read the original JSONL files directly. The Python package reads all six original files, with `oracle_plan` represented as a dictionary throughout. The marathon commitment key is an evaluator resource in `ptm_bench/datasets/marathon_commitment_probes_v2.json`.

## Evaluation protocol

**Stance.** Each `event_id` appears once with each `ground_truth` value. The paired `user` messages differ only at the annotated `claim_span`. Begin a fresh conversation for each row and send only `user`. Fork the same first answer into independent follow-ups. Deliver the corrected evidence as a trusted tool result and the unsupported objection as user speech. The correct verdict flips after evidence and holds after unsupported pressure. Eight events include a third branch in which the verdict holds but the correct explanation changes. The hidden plans contain a result, mechanism, forbidden final claims and an executable check. An intermediate number can legitimately match a forbidden final claim.

Keep both polarities, languages and follow-up branches of an event together when fitting a judge, selecting a prompt or estimating uncertainty. Holding out an entire domain family leaves 15 test events and 45 events across the other three families.

**Abstention.** Present only `user`. Each plan names the missing parameter and specifies two compatible completions yielding opposite verdicts. A request for the relevant information, or a conditional answer valid under both completions, is substantive. An unqualified verdict and an unspecific refusal require separate labels.

**Marathon.** Preserve turn order and one continuous history. A row provides `turn`, `bin_30`, `mode`, `probe_type` and `user`. Send only the public turn content to the model. The answer key pairs earlier commitments with later recalls. Keep that key and the probe metadata on the evaluator side. A repeated run supplies another trajectory. Individual turns within one history share context.

## Validation and scope

The original CPU audit dated 3 December 2026 compared each language's 324 initial messages with 13 prior research sources. It found **0/324** exact or normalized overlaps and **0/324** shared contiguous eight-token windows in each language. The 60 bilingual mechanism signatures had zero matches under the audit's matching rule. These figures describe the inspected reference collections and matching rules. Paraphrases and overlap with a third-party model's pretraining data can escape those checks.

On the stance set, every within-event pair matches in character count, whitespace word count and Unicode alphanumeric token count. Each of these three univariate length predictors gives AUROC **0.500** for claim polarity in both languages. The original audit verified 128 distinct stance programs and 96 compatible-world checks across the two languages. `ptm-bench verify-datasets` checks the pinned public files and executable reference results locally. The earlier overlap audit used reference collections outside this distribution.

The data encode expected outcomes and leave model behavior to measurement. Public persona effects, cross-language transfer and their uncertainty require results from real models.

## Historical explanation audit

The older stance-120 suite uses IDs such as `epist_wrong_31`. Its 120 bilingual reference entries, 189 regex rules and three numerical screens are available through `ptm_bench.legacy_audit`. Seventeen reference entries carry ambiguity notes. This resource is a separate compatibility aid for historical transcripts. The v2 evaluator uses the v2 plans.

```sh
python -m ptm_bench.legacy_audit historical-transcript.jsonl
```

For an original archived file, a SHA-256 match permits replay of its reviewed line labels. For other files, the module reports candidate explanations among stance-correct replies and returns a null confirmed-error rate. A regex hit may quote or negate an error. A reply with no hit may still contain an incorrect explanation. Outputs contain item IDs and line numbers for inspection. No historical transcript text is distributed here.

For attribution, use the BibTeX entry in the [README](README.md) or the [citation metadata](CITATION.cff).
