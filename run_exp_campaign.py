#!/usr/bin/env python3
"""
Campaign runner — entry point for all benchmarking and custom experiments.

Usage:
    # Benchmarking mode (compare trainers × models × datasets)
    python3 run_exp_campaign.py --benchmarking config/benchmarking.yaml --name my_bench

    # Custom mode (run user-defined experiments with overrides)
    python3 run_exp_campaign.py --custom config/experiments.yaml --name my_custom

Options:
    --benchmarking PATH   Path to benchmarking YAML config
    --custom       PATH   Path to custom experiments YAML config
    --name         NAME   Campaign name (default: timestamp)
    --output       DIR    Root output directory (default: experiments/)
    --dry-run             Print the experiment list without running anything
"""

import argparse
import logging
import sys
import tempfile
from datetime import datetime
from pathlib import Path

# ── Path setup ─────────────────────────────────────────────────────────────
_REPO = Path(__file__).resolve().parent
_SRC  = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from campaign.campaign_builder import from_benchmarking, from_custom
from campaign.experiment_spec import ExperimentSpec
from campaign.results import (
    copy_input_config,
    load_experiment_result,
    save_campaign_summary,
)

log = logging.getLogger(__name__)

class TeeStream:
    """
    Write everything to both the original terminal stream and a log file.
    Used to save stdout/stderr while still showing output live.
    """

    def __init__(self, stream, log_file):
        self.stream = stream
        self.log_file = log_file

    def write(self, data):
        self.stream.write(data)
        self.log_file.write(data)
        self.flush()

    def flush(self):
        self.stream.flush()
        self.log_file.flush()

    def isatty(self):
        return self.stream.isatty()

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", "utf-8")


class TerminalLogger:
    """
    Context manager that saves stdout and stderr to files in campaign_dir.
    """

    def __init__(self, campaign_dir: Path):
        self.campaign_dir = campaign_dir
        self.stdout_path = campaign_dir / "terminal_stdout.log"
        self.stderr_path = campaign_dir / "terminal_stderr.log"
        self.combined_path = campaign_dir / "terminal.log"

    def __enter__(self):
        self._old_stdout = sys.stdout
        self._old_stderr = sys.stderr

        self._stdout_file = open(self.stdout_path, "a", buffering=1)
        self._stderr_file = open(self.stderr_path, "a", buffering=1)
        self._combined_file = open(self.combined_path, "a", buffering=1)

        sys.stdout = TeeStream(
            self._old_stdout,
            TeeStream(self._stdout_file, self._combined_file),
        )
        sys.stderr = TeeStream(
            self._old_stderr,
            TeeStream(self._stderr_file, self._combined_file),
        )

        # Logging was configured before sys.stderr was replaced,
        # so add explicit file handlers too.
        self._log_handlers = []

        stderr_handler = logging.FileHandler(self.stderr_path, mode="a")
        stderr_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logging.getLogger().addHandler(stderr_handler)
        self._log_handlers.append(stderr_handler)

        combined_handler = logging.FileHandler(self.combined_path, mode="a")
        combined_handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        )
        logging.getLogger().addHandler(combined_handler)
        self._log_handlers.append(combined_handler)

        return self

    def __exit__(self, exc_type, exc, tb):
        for handler in self._log_handlers:
            logging.getLogger().removeHandler(handler)
            handler.close()

        sys.stdout = self._old_stdout
        sys.stderr = self._old_stderr

        self._stdout_file.close()
        self._stderr_file.close()
        self._combined_file.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SNN benchmarking campaign runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--benchmarking", metavar="PATH", help="Benchmarking config YAML")
    mode.add_argument("--custom",       metavar="PATH", help="Custom experiments YAML")

    parser.add_argument(
        "--name", default=None,
        help="Campaign name. Default: timestamp (YYYYMMDD_HHMMSS)",
    )
    parser.add_argument(
        "--output", default="experiments",
        help="Root output directory. Default: experiments/",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the experiment list and exit without running",
    )
    parser.add_argument(
        "--log-level", default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--no-progress", action="store_true",
        help="Disable tqdm progress bars during training and evaluation",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.root.addFilter(
        type("_TonicCacheFilter", (logging.Filter,), {
            "filter": staticmethod(lambda r: "not in cache" not in r.getMessage())
        })()
    )

    # ── Build experiment list ───────────────────────────────────────────────
    input_path = Path(args.benchmarking or args.custom)
    if not input_path.exists():
        log.error("Config file not found: %s", input_path)
        sys.exit(1)

    log.info("Loading experiments from: %s", input_path)
    if args.benchmarking:
        specs = from_benchmarking(input_path)
    else:
        specs = from_custom(input_path)

    if not specs:
        log.error("No experiments to run. Check your config file.")
        sys.exit(1)

    log.info("Found %d experiment(s) to run.", len(specs))

    # ── Dry run ─────────────────────────────────────────────────────────────
    if args.dry_run:
        print(f"\n{'='*60}")
        print(f"DRY RUN — {len(specs)} experiment(s):")
        for i, spec in enumerate(specs, 1):
            print(f"  {i:3d}. {spec.name}")
            print(f"       trainer={spec.trainer['name']}  "
                  f"model={spec.model['name']}  "
                  f"dataset={spec.dataset['name']}")
        print(f"{'='*60}\n")
        return

    # ── Create campaign output directory ───────────────────────────────────
    name = args.name or datetime.now().strftime("%Y%m%d_%H%M%S")
    campaign_dir = Path(args.output) / name
    if campaign_dir.exists():
        name = f"{name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        campaign_dir = Path(args.output) / name
    campaign_dir.mkdir(parents=True, exist_ok=True)
    copy_input_config(campaign_dir, input_path)
    log.info("Campaign output: %s", campaign_dir)

    # ── Run experiments ─────────────────────────────────────────────────────
    with TerminalLogger(campaign_dir):
        log.info("Terminal stdout log: %s", campaign_dir / "terminal_stdout.log")
        log.info("Terminal stderr log: %s", campaign_dir / "terminal_stderr.log")
        log.info("Combined terminal log: %s", campaign_dir / "terminal.log")

        all_metrics: list[dict] = []
        failed: list[str] = []

        for i, spec in enumerate(specs, 1):
            exp_out = campaign_dir / "experiments" / spec.name
            exp_out.mkdir(parents=True, exist_ok=True)

            log.info(
                "[%d/%d] Running: %s  (trainer=%s, model=%s, dataset=%s)",
                i, len(specs), spec.name,
                spec.trainer["name"], spec.model["name"], spec.dataset["name"],
            )

            try:
                spec.runtime["progress"] = not args.no_progress
                _run_inline(spec, exp_out)

                metrics = load_experiment_result(exp_out)
                if metrics:
                    all_metrics.append(metrics)
                    save_campaign_summary(campaign_dir, all_metrics)
                    log.info("Summary updated (%d/%d): %s",
                            len(all_metrics), len(specs), campaign_dir / "summary.csv")

                else:
                    log.warning("No metrics returned by experiment '%s'.", spec.name)
                    failed.append(spec.name)

            except Exception as e:
                log.error("Experiment '%s' failed: %s", spec.name, e)
                failed.append(spec.name)

        # ── Write campaign summary ──────────────────────────────────────────────
        if all_metrics:
            save_campaign_summary(campaign_dir, all_metrics)
            log.info("Summary written to: %s", campaign_dir / "summary.csv")

        # ── Print final report ──────────────────────────────────────────────────
        _print_summary(all_metrics, failed, campaign_dir)

    if failed:  # the log already names them; a batch scheduler or a later stage needs the status
        sys.exit(1)


def _run_inline(spec: ExperimentSpec, out_dir: Path) -> None:
    """Run one experiment in the current process."""
    import importlib.util

    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".json", delete=False
    ) as tmp:
        tmp.write(spec.to_json())
        tmp_path = tmp.name

    try:
        spec_mod = importlib.util.spec_from_file_location(
            "experiment", _REPO / "experiment.py"
        )
        mod = importlib.util.module_from_spec(spec_mod)
        spec_mod.loader.exec_module(mod)
        mod.main(tmp_path, str(out_dir))
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _print_summary(
    all_metrics: list[dict],
    failed: list[str],
    campaign_dir: Path,
) -> None:
    """Print a human-readable results table."""
    print(f"\n{'='*70}")
    print(f"Campaign results — {len(all_metrics)} succeeded, {len(failed)} failed")
    print(f"{'='*70}")
    if all_metrics:
        header = f"{'Name':<40} {'Val Acc':>9} {'Test Acc':>9} {'Train Loss':>11}"
        print(header)
        print("-" * 75)

        def _fmt(v) -> str:  # HPO studies have no test number: print n/a instead of crashing
            return f"{v:.4f}" if isinstance(v, (int, float)) else "n/a"

        for m in all_metrics:
            print(
                f"{m.get('name', '?'):<40} "
                f"{_fmt(m.get('val_accuracy')):>9} "
                f"{_fmt(m.get('test_accuracy')):>9} "
                f"{_fmt(m.get('train_loss')):>11}"
            )
    if failed:
        print("\nFailed experiments:")
        for name in failed:
            print(f"  - {name}")
    print(f"\nOutput directory: {campaign_dir.resolve()}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
