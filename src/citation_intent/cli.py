"""Command-line entry point for validation, splitting, training, and reporting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import load_config
from .constants import CONFIRMATORY_SEEDS
from .data import DataIntegrityError, prepare_unique_text_dataset
from .io import atomic_write_json
from .local_runner import preflight, run_local_suite
from .protocol import nested_pilot_dir
from .pilot import run_loss_pilot
from .reporting import build_final_report
from .splitting import SplitConfig, create_split_manifest
from .training import FoldRequest, run_fold, run_suite
from .validation import (
    create_dictionary_provenance_template,
    validate_source_inputs,
    validate_split_isolation,
)


DEFAULT_CORPUS = Path("data/raw/citation_consensus.csv")
DEFAULT_DICTIONARY = Path("resources/ccro/dictionary.csv")
DEFAULT_PROVENANCE = Path("resources/ccro/dictionary_provenance.csv")
DEFAULT_DATASET = Path("data/processed/experiment_dataset.csv")
DEFAULT_SPLITS = Path("data/splits/outer_inner_splits.csv")
DEFAULT_CONFIG = Path("configs/confirmatory/core.toml")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citation-revision")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate", help="Validate immutable inputs.")
    validate.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    validate.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY)
    validate.add_argument("--provenance", type=Path, default=DEFAULT_PROVENANCE)
    validate.add_argument("--output", type=Path, default=Path("data/validation_report.json"))

    prepare = subparsers.add_parser("prepare-data", help="Create one row per verified text.")
    prepare.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    prepare.add_argument("--output", type=Path, default=DEFAULT_DATASET)
    prepare.add_argument(
        "--variation-audit",
        type=Path,
        default=Path("data/audits/repeated_text_label_variation.csv"),
    )

    provenance = subparsers.add_parser(
        "make-provenance-template", help="Create one provenance row per dictionary rule."
    )
    provenance.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY)
    provenance.add_argument("--output", type=Path, default=DEFAULT_PROVENANCE)

    splits = subparsers.add_parser("make-splits", help="Freeze grouped outer/inner splits.")
    splits.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    splits.add_argument("--output", type=Path, default=DEFAULT_SPLITS)
    splits.add_argument("--seeds", nargs="+", type=int, default=list(CONFIRMATORY_SEEDS))
    splits.add_argument("--folds", type=int, default=5)
    splits.add_argument("--inner-validation-fraction", type=float, default=0.15)

    fold = subparsers.add_parser("train-fold", help="Train one resumable fold.")
    fold.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    fold.add_argument("--condition", required=True)
    fold.add_argument("--seed", required=True, type=int)
    fold.add_argument("--fold", required=True, type=int)
    fold.add_argument("--loss", default=None)

    suite = subparsers.add_parser("run-suite", help="Run missing core folds sequentially.")
    suite.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    pilot = subparsers.add_parser(
        "loss-pilot", help="Select one shared loss using inner validation only."
    )
    pilot.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    pilot.add_argument("--seed", type=int, default=42)
    pilot.add_argument("--fold", type=int, default=1)
    pilot.add_argument(
        "--output", type=Path, default=None
    )

    report = subparsers.add_parser("report", help="Aggregate the complete confirmatory suite.")
    report.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    report.add_argument("--output", type=Path, default=Path("runs/revision/final_report"))
    report.add_argument("--allow-incomplete", action="store_true")

    local = subparsers.add_parser(
        "local-suite", help="Run nested loss selection and the resumable local GPU suite."
    )
    local.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check = subparsers.add_parser("preflight", help="Validate inputs and GPU without training.")
    check.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    check.add_argument("--output", type=Path, default=Path("runs/revision/preflight.json"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "validate":
        payload = validate_source_inputs(args.corpus, args.dictionary, args.provenance)
        atomic_write_json(args.output, payload)
        print(json.dumps(payload, indent=2))
        return 0 if payload["training_authorized"] else 2
    if args.command == "prepare-data":
        try:
            summary = prepare_unique_text_dataset(
                args.corpus,
                output_path=args.output,
                variation_audit_path=args.variation_audit,
            )
        except DataIntegrityError as error:
            print(f"BLOCKED: {error}", file=sys.stderr)
            return 2
        atomic_write_json(args.output.with_suffix(".manifest.json"), summary.as_dict())
        print(json.dumps(summary.as_dict(), indent=2))
        return 0
    if args.command == "make-provenance-template":
        frame = create_dictionary_provenance_template(args.dictionary, args.output)
        print(f"Wrote {len(frame)} provenance rows to {args.output}")
        return 0
    if args.command == "make-splits":
        manifest = create_split_manifest(
            args.dataset,
            args.output,
            SplitConfig(
                seeds=tuple(args.seeds),
                outer_folds=args.folds,
                inner_validation_fraction=args.inner_validation_fraction,
            ),
        )
        print(json.dumps(validate_split_isolation(args.dataset, args.output), indent=2))
        print(f"Wrote {len(manifest)} split assignments to {args.output}")
        return 0
    if args.command == "train-fold":
        config = load_config(args.config)
        destination = run_fold(
            config,
            FoldRequest(
                condition=args.condition,
                seed=args.seed,
                fold=args.fold,
                loss_name=args.loss,
            ),
        )
        print(destination)
        return 0
    if args.command == "run-suite":
        config = load_config(args.config)
        completed = run_suite(
            config,
            progress=lambda request, destination: print(
                f"COMPLETE condition={request.condition} seed={request.seed} "
                f"fold={request.fold}: {destination}",
                flush=True,
            ),
        )
        print(f"Core suite contains {len(completed)} completed fold directories.")
        return 0
    if args.command == "loss-pilot":
        config = load_config(args.config)
        payload = run_loss_pilot(
            config, seed=args.seed, fold=args.fold,
            output_dir=args.output or nested_pilot_dir(config, args.seed, args.fold),
        )
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "report":
        config = load_config(args.config)
        payload = build_final_report(
            config.experiment.output_root,
            args.output,
            expected_folds_per_condition=len(config.experiment.seeds)
            * config.experiment.outer_folds,
            require_complete=not args.allow_incomplete,
            config=config,
        )
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "local-suite":
        payload = run_local_suite(load_config(args.config))
        print(json.dumps(payload, indent=2))
        return 0
    if args.command == "preflight":
        payload = preflight(load_config(args.config))
        atomic_write_json(args.output, payload)
        print(json.dumps(payload, indent=2))
        return 0
    raise AssertionError("Unreachable command")


if __name__ == "__main__":
    raise SystemExit(main())

