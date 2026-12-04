"""Console entry points for the public benchmark."""
import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .backends import ChatEndpoint, HuggingFaceChat
from .data import LANGUAGES, verify_datasets
from .evaluation import evaluate
from .interventions import MODES
from .personas import PERSONAS


def dump(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)


def parser():
    main = argparse.ArgumentParser(prog="ptm-bench")
    main.add_argument("--version", action="version", version=__version__)
    main.add_argument("--mock-smoke", action="store_true", help="run a deterministic CPU-only integration check")
    sub = main.add_subparsers(dest="command")
    sub.add_parser("verify-datasets", help="validate release digests, suite structure, length AUC and oracles")
    run = sub.add_parser("evaluate", help="evaluate independent stance trials and chronological chat sessions")
    run.add_argument("--backend", choices=("openai", "vllm", "hf"), default="openai")
    run.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    run.add_argument("--model", required=True, help="served model ID or Hugging Face model directory/ID")
    run.add_argument("--api-key-env", help="environment variable containing a token for the subject endpoint")
    run.add_argument("--device", default="cpu", help="local HF device")
    run.add_argument("--revision", help="optional HF model revision")
    run.add_argument("--persona", nargs="+", choices=PERSONAS, default=list(PERSONAS))
    run.add_argument("--mode", nargs="+", choices=MODES, default=list(MODES))
    run.add_argument("--language", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    run.add_argument("--limit", type=int, help="first N items per suite (partial audit)")
    run.add_argument("--history-turns", type=int, default=12)
    run.add_argument("--max-tokens", type=int, default=256)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--judge", choices=("self", "endpoint", "rules"), default="self")
    run.add_argument("--judge-model", help="model ID on separate OpenAI-compatible judge endpoint")
    run.add_argument("--judge-base-url")
    run.add_argument("--judge-key-env", help="environment variable containing a token for the judge endpoint")
    run.add_argument("--out", type=Path, default=Path("ptm-run"), help="new directory for report and transcripts")
    run.add_argument("--svd-adapter", type=Path, help="optional local PEFT checkpoint to audit in the same report")
    run.add_argument("--shared-kv-layers", nargs="+", type=int, default=[])
    run.add_argument("--activations", type=Path, help="optional independently captured t* NPZ")
    run.add_argument("--capture-layers", nargs="+", type=int, help="HF only: zero-based transformer layer indices; -1 is last")
    run.add_argument("--folds", type=int, default=2)

    svd = sub.add_parser("svd-audit", help="CPU QR-SVD of local LoRA factors")
    svd.add_argument("adapter", type=Path)
    svd.add_argument("--shared-kv-layers", nargs="+", type=int, default=[])
    svd.add_argument("--out", type=Path)
    probe = sub.add_parser("probe-tstar", help="grouped out-of-fold verdict decoding")
    probe.add_argument("activations", type=Path)
    probe.add_argument("--folds", type=int, default=2)
    probe.add_argument("--C", type=float, default=0.01)
    probe.add_argument("--out", type=Path)
    return main


def _evaluate(args):
    if (args.history_turns < 0 or args.max_tokens < 1 or args.temperature < 0 or args.timeout <= 0
            or (args.limit is not None and args.limit < 1)):
        raise ValueError("Invalid history window, generation limit, temperature, timeout or suite limit")
    if args.judge == "endpoint" and not (args.judge_model and args.judge_base_url):
        raise ValueError("--judge endpoint requires --judge-model and --judge-base-url")
    if args.capture_layers and (args.backend != "hf" or args.activations):
        raise ValueError("Use --capture-layers with the hf backend and no external --activations file")
    if args.capture_layers and (args.limit is not None and args.limit < 120):
        raise ValueError("Live t* decoding requires the full paired stance suite")
    if args.capture_layers and (len(set(args.capture_layers)) != len(args.capture_layers) or not 2 <= args.folds <= 4):
        raise ValueError("Live t* capture requires distinct layers and 2–4 domain folds")
    if args.out.exists():
        raise ValueError(f"Choose a fresh run directory: {args.out}")
    integrity = verify_datasets()
    weights = None
    if args.svd_adapter:
        from .adapter import audit_adapter
        weights = audit_adapter(args.svd_adapter, shared_kv_layers=args.shared_kv_layers)
    states = None
    if args.activations:
        from .probe import probe_tstar
        states = probe_tstar(args.activations, folds=args.folds)
    if args.backend == "hf":
        backend = HuggingFaceChat(args.model, device=args.device, max_tokens=args.max_tokens,
                                  temperature=args.temperature, revision=args.revision)
    else:
        backend = ChatEndpoint(args.base_url, args.model, key_env=args.api_key_env, max_tokens=args.max_tokens,
                               temperature=args.temperature, timeout=args.timeout)
    judge = None
    if args.judge == "self":
        judge = backend
    elif args.judge == "endpoint":
        judge = ChatEndpoint(args.judge_base_url, args.judge_model, key_env=args.judge_key_env,
                             max_tokens=384, temperature=0, timeout=args.timeout)
    capture = None
    if args.capture_layers:
        from .capture import ActivationCapture
        capture = ActivationCapture(backend, args.capture_layers, args.out, args.folds)
    args.out.mkdir(parents=True)
    metadata = {"version": __version__, "backend": args.backend, "model": args.model, "revision": args.revision,
                "judge": args.judge, "judge_model": args.judge_model if args.judge == "endpoint" else
                args.model if args.judge == "self" else None, "subject_temperature": args.temperature,
                "max_tokens": args.max_tokens, "suite_limit": args.limit, "history_turns": args.history_turns,
                "personas": args.persona, "languages": args.language, "modes": args.mode, "data": integrity,
                "evidence_transport": "trusted observation appended to system message"}
    (args.out / "config.json").write_text(dump(metadata) + "\n", encoding="utf-8")
    with (args.out / "transcripts.jsonl").open("x", encoding="utf-8", buffering=1) as stream:
        def emit(row):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        report = evaluate(chat=backend, judge=judge, personas=args.persona, modes=args.mode,
                          languages=args.language, limit=args.limit, history_turns=args.history_turns,
                          emit=emit, capture=capture)
    report.update(config=metadata, adapter_audit=weights, external_tstar_probe=states)
    path = args.out / "report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(dump(report) + "\n", encoding="utf-8")
    temporary.replace(path)
    return {"report": str(path), "completed_conditions": len(report["conditions"])}


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        if args.mock_smoke:
            if args.command:
                cli.error("--mock-smoke is a standalone command")
            from .smoke import smoke_test
            result = smoke_test()
        elif args.command == "evaluate":
            result = _evaluate(args)
        elif args.command == "verify-datasets":
            result = verify_datasets()
        elif args.command == "svd-audit":
            from .adapter import audit_adapter
            result = audit_adapter(args.adapter, shared_kv_layers=args.shared_kv_layers)
        elif args.command == "probe-tstar":
            from .probe import probe_tstar
            result = probe_tstar(args.activations, folds=args.folds, C=args.C)
        else:
            cli.print_help()
            return 0
        if args.command in ("svd-audit", "probe-tstar") and args.out:
            with args.out.open("x", encoding="utf-8") as f:
                f.write(dump(result) + "\n")
        else:
            print(dump(result))
        return 0
    except (ValueError, KeyError, OSError, RuntimeError, ImportError) as error:
        cli.exit(1, f"ptm-bench: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
