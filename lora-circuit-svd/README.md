# `lora-circuit-svd`

**Exact QR-SVD diagnostics and Frobenius-norm-matched LoRA controls**

Companion to *Concession Aversion: Why Skeptical Language Model Personas Reject True Claims*, Petr Shipitsin and Cohærence Research, technical report v4.1 (2026). [arXiv:2612.25095](https://arxiv.org/abs/2612.25095) | [Paper PDF](../paper/Concession_Aversion_v4.1_Shipitsin_2026.pdf) | [Verified metrics](../verified_metrics_ledger.json)

## What the tool computes

For a PEFT update $\Delta W=(\alpha/r)BA$, thin QR decompositions of $B$ and $A^T$ reduce its singular spectrum to an $r \times r$ SVD. The NumPy CLI runs on CPU and reports spectral energy, stable rank and the uniform scale that matches the Frobenius norm of an asymmetric Q/K versus V/O edit. On the study's 31B adapter, the leading component carried a mean 61.33% of energy across 50 explicitly stored V matrices, 62.00% across all 60 logical V positions (including ten with shared K/V), and 68.60% across O matrices.

The exporter writes four controls for testing whether an observed change follows from suppressing V/O or from shrinking the whole adapter.

1. `ctrl_unscaled_100_100`: $(\gamma_{qk}, \gamma_{vo}) = (1.0, 1.0)$
2. `ctrl_asymmetric`: $(\gamma_{qk}, \gamma_{vo})$, e.g., $(0.78, 0.45)$
3. `ctrl_uniform_matched`: $(\gamma_{\text{uni}}, \gamma_{\text{uni}})$ where
   $$\gamma_{\text{uni}} = \sqrt{\frac{\gamma_{qk}^2 E_{qk} + \gamma_{vo}^2 E_{vo}}{E_{qk} + E_{vo}}}, \quad \|\Delta W_{\text{uni}}\|_F \equiv \|\Delta W_{\text{asym}}\|_F$$
4. `ctrl_inverted`: $(\gamma_{vo}, \gamma_{qk})$

Includes built-in support for `Gemma 4` shared-$K \equiv V$ attention layers (`--keqv-layers 5,11,17,23,29,35,41,47,53,59` and `--vllm-gemma4-remap`).

---

## Where the weight edits enter the study

Section 3 covers **Localized Weight & Sparse Column Editing** on Gemma-4-26B-A4B. AdamW trained low-rank updates, and gradients selected MLP columns. The historical table counts 2,388 diagnostic calls. Section 4 pairs algebraic QR-SVD with a separate **gradient-free Weight-Space Programming (WSP)** experiment on the trained 31B adapter. Claude Opus 5.5, GPT-6.2-Astra and Gemini 4 Carbon each received the same 60-layer spectral passport and static vocabulary projections of V/O singular directions. Their patches specified component multipliers before evaluation. The CLI above implements the algebraic controls. The experimental passport and patch protocol are documented separately. [Patch specification](../../flagship_triathlon/WSP_PATCH_SPEC.md) · [Takehi et al., MIT CSAIL](https://rikiyat.github.io/blog/weight-space-programming/)

The behavioral target was **Concession Aversion**, a skeptical persona's failure to acknowledge a correct claim. In the Russian v4.1+ circuit experiment, both the free base persona and the v4.7 adapter acknowledged 34/60 true claims while refuting 59/60 myths. In the separate WSP arena, Carbon-Raw reached 203/240 strict hits. The free base reached 198/240 on stance and 196/240 strict. On Russian strict hits, Carbon-Raw gained 14 and lost one against Full LoRA (exact paired $p=0.00098$, Holm $p=0.09961$). Carbon-Frob at norm 1.487746 gained 11 and lost two ($p=0.0225$, Holm $p=1$). The text-style and factual scores varied across patches. The tagless one-pass prompt in v4.1+ gave 239/240 correct spoken stances on base and 240/240 on LoRA.

## Quick Start

Requirements: Python 3.10+ and `numpy`.

```bash
# 1. Inspect Q/K vs V/O stable rank, spectral norms, and exact norm-matched uniform scale
python lora_circuit_svd.py analyze /path/to/peft_checkpoint \
  --qk-scale 0.78 --vo-scale 0.45 \
  --keqv-layers 5,11,17,23,29,35,41,47,53,59

# 2. Export 4 BF16 .safetensors control adapters ready for vLLM `--lora-modules`
python lora_circuit_svd.py export-controls /path/to/peft_checkpoint ./controls_out \
  --qk-scale 0.78 --vo-scale 0.45 \
  --keqv-layers 5,11,17,23,29,35,41,47,53,59 \
  --vllm-gemma4-remap
```

---

## Citation

```bibtex
@techreport{shipitsin2026checking,
  title       = {Concession Aversion: Why Skeptical Language Model Personas Reject True Claims},
  author      = {Shipitsin, Petr and {Coh{\ae}rence Research}},
  institution = {coh{\ae}rence},
  year        = {2026},
  note        = {Technical report v4.1}
}
```

## License

MIT License. Copyright (c) 2026 Petr Shipitsin, Cohærence Research.
