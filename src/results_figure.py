#!/usr/bin/env python3
"""
results_figure.py: rebuild Fig. 4 (and the accuracy tables) from run records alone.

Reads every run folder found under <runs_dir> (a folder that holds a ``metrics.json``) and uses
nothing but that file: no README, no summary.csv. A cell is trainer x model x dataset; it shows
mean +- std over its seeds and the seed count n. A cell whose mean accuracy is within
CHANCE_MARGIN of 1/classes is flagged. Two runs with the same seed in one cell is an error.

Usage:
    python src/results_figure.py <runs_dir> [--output DIR] [--format png|svg]

Writes ``fig4_heatmap.<fmt>`` and ``fig4_tables.md`` in the output directory (default: runs_dir).
"""

import argparse
import json
import math
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# A cell is "at chance" when mean accuracy <= 1/classes + CHANCE_MARGIN (absolute, 5 points).
CHANCE_MARGIN = 0.05

TRAINER_DISPLAY = {
    "bptt": "BPTT", "ostl": "OSTL", "osttp": "OSTTP", "eprop": "E-prop",
    "esd_rtrl": "ESD-RTRL", "es_d_rtrl": "ESD-RTRL", "etlp": "ETLP", "stsf": "STSF", "drtp": "DRTP",
    "ottt": "OTTT", "otpe": "OTPE", "decolle": "DECOLLE", "stop": "STOP",
    "tp": "TP", "ell": "ELL", "fell": "FELL", "bell": "BELL", "stllr": "STLLR",
}
MODEL_DISPLAY = {
    "fc_snn": "FC-SNN", "conv_snn": "Conv-SNN", "r_snn": "R-SNN", "vgg9": "VGG9",
}
DATASET_DISPLAY = {
    "mnist": "MNIST", "fashionmnist": "Fashion-MNIST", "cifar10": "CIFAR-10",
    "svhn": "SVHN", "nmnist": "N-MNIST", "dvsgesture": "DVSGesture",
    "dvscifar10": "DVS-CIFAR10", "shd": "SHD",
}


class DuplicateSeedError(ValueError):
    """Two runs with the same seed in one cell."""


@dataclass
class Run:
    folder: Path
    trainer: str
    model: str
    dataset: str
    accuracy: float
    seed: int | None  # None for records written before EV2


@dataclass
class Cell:
    trainer: str
    model: str
    dataset: str
    runs: list = field(default_factory=list)
    chance: float = 0.0

    @property
    def accs(self) -> list[float]:
        return [r.accuracy for r in self.runs]

    @property
    def n(self) -> int:
        return len(self.runs)

    @property
    def mean(self) -> float:
        return statistics.fmean(self.accs)

    @property
    def std(self) -> float | None:
        return statistics.stdev(self.accs) if self.n > 1 else None

    @property
    def at_chance(self) -> bool:
        return self.mean <= self.chance + CHANCE_MARGIN


def legend() -> str:
    return (
        f"mean ± std over seeds, n = seeds in the cell; hatched red cell = mean accuracy within "
        f"{CHANCE_MARGIN * 100:.0f} points of chance (1/classes)"
    )


def _display(table: dict, key: str, upper: bool = False) -> str:
    return table.get(key.lower(), key.upper() if upper else key)


def load_runs(root: Path) -> list[Run]:
    """Every run folder under ``root`` (it holds a metrics.json), read from that file only."""
    root = Path(root)
    runs: list[Run] = []

    def walk(d: Path) -> None:
        m = d / "metrics.json"
        if m.is_file():  # a run folder: its sub-folders (trials, optuna) are not runs
            rec = json.loads(m.read_text())
            runs.append(
                Run(
                    folder=d,
                    trainer=rec["trainer"],
                    model=rec["model"],
                    dataset=rec["dataset"],
                    accuracy=float(rec["test_accuracy"]),
                    seed=rec.get("seed"),
                )
            )
            return
        for sub in sorted(p for p in d.iterdir() if p.is_dir()):
            walk(sub)

    walk(root)
    return runs


def build_cells(runs: list[Run]) -> list[Cell]:
    """Group runs by trainer x model x dataset; two equal seeds in a cell raise."""
    from datasets import NUM_CLASSES

    cells: dict[tuple, Cell] = {}
    for r in runs:
        if r.dataset not in NUM_CLASSES:
            raise KeyError(f"no class count for dataset '{r.dataset}' (folder {r.folder})")
        key = (r.trainer, r.model, r.dataset)
        cell = cells.setdefault(
            key, Cell(*key, chance=1.0 / NUM_CLASSES[r.dataset])
        )
        for other in cell.runs:
            if other.seed == r.seed:
                raise DuplicateSeedError(
                    f"cell {key}: seed {r.seed} appears twice, in {other.folder} and {r.folder}"
                )
        cell.runs.append(r)
    return sorted(cells.values(), key=lambda c: (c.dataset, c.trainer, c.model))


def _text(cell: Cell) -> str:
    if cell.std is None:
        return f"{cell.mean * 100:.1f}% (n=1)"
    return f"{cell.mean * 100:.1f}% ± {cell.std * 100:.1f} (n={cell.n})"


def make_tables(cells: list[Cell]) -> str:
    """One Markdown table per dataset (trainer rows, model columns)."""
    lines = []
    for dataset in sorted({c.dataset for c in cells}):
        sub = {(c.trainer, c.model): c for c in cells if c.dataset == dataset}
        trainers = sorted({t for t, _ in sub})
        models = sorted({m for _, m in sub})
        lines += [f"### {_display(DATASET_DISPLAY, dataset)}", ""]
        lines.append("| Algorithm | " + " | ".join(_display(MODEL_DISPLAY, m) for m in models) + " |")
        lines.append("|---" * (len(models) + 1) + "|")
        for t in trainers:
            row = f"| {_display(TRAINER_DISPLAY, t, True)} |"
            for m in models:
                c = sub.get((t, m))
                row += " — |" if c is None else f" {_text(c)}{' (chance)' if c.at_chance else ''} |"
            lines.append(row)
        lines.append("")
    lines.append(f"*{legend()}*")
    return "\n".join(lines) + "\n"


def render(cells: list[Cell], path: Path) -> None:
    """Heatmap: one panel per dataset, rows trainers, columns models, colour = mean accuracy."""
    datasets = sorted({c.dataset for c in cells})
    if len(datasets) > 8:
        raise ValueError(f"heatmap grid supports at most 8 datasets, found {len(datasets)}")
    trainers = sorted({c.trainer for c in cells})
    models = sorted({c.model for c in cells})
    ncols = min(len(datasets), 4)
    nrows = math.ceil(len(datasets) / ncols)
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(max(2.2 * len(models) * ncols + 3.0, 16), max(1.15 * len(trainers) * nrows + 3.2, 8)),
        squeeze=False,
    )
    flat = axes.ravel()
    norm = matplotlib.colors.Normalize(vmin=0.0, vmax=1.0)
    im = None
    for ax, dataset in zip(flat, datasets):
        mat = np.full((len(trainers), len(models)), np.nan)
        by = {(c.trainer, c.model): c for c in cells if c.dataset == dataset}
        for (t, m), c in by.items():
            mat[trainers.index(t), models.index(m)] = c.mean
        im = ax.imshow(mat, cmap=plt.cm.YlGn, norm=norm, aspect="auto")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_display(MODEL_DISPLAY, m) for m in models], rotation=28, ha="right", fontsize=12)
        ax.set_yticks(range(len(trainers)))
        ax.set_yticklabels([_display(TRAINER_DISPLAY, t, True) for t in trainers], fontsize=12)
        ax.set_title(_display(DATASET_DISPLAY, dataset), fontsize=15, fontweight="bold")
        for ri, t in enumerate(trainers):
            for ci, m in enumerate(models):
                c = by.get((t, m))
                if c is None:
                    ax.text(ci, ri, "—", ha="center", va="center", color="#bbbbbb", fontsize=12)
                    continue
                ax.text(
                    ci, ri, _text(c).replace(" (n=", "\n(n="),
                    ha="center", va="center", fontsize=9, fontweight="bold",
                    color="white" if c.mean > 0.65 else "#1a1a1a",
                )
                if c.at_chance:
                    ax.add_patch(
                        Rectangle((ci - 0.5, ri - 0.5), 1, 1, fill=False, hatch="///",
                                  edgecolor="#c0392b", linewidth=2)
                    )
    for ax in flat[len(datasets):]:
        ax.set_visible(False)
    fig.suptitle("NeuroTrain: test accuracy per trainer × model × dataset", fontsize=17, fontweight="bold", y=0.99)
    fig.text(0.5, 0.005, legend(), ha="center", fontsize=11)
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.93])
    if im is not None:
        cb = fig.colorbar(im, ax=list(flat), orientation="horizontal", fraction=0.02, pad=0.08, aspect=50)
        cb.set_label("Test accuracy (mean over seeds)")
        cb.ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x * 100:.0f}%"))
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Fig. 4 and tables from run folders' metrics.json.")
    ap.add_argument("runs_dir", type=Path, help="folder containing run folders")
    ap.add_argument("--output", type=Path, default=None, help="output folder (default: runs_dir)")
    ap.add_argument("--format", choices=["png", "svg"], default="png")
    args = ap.parse_args(argv)

    runs = load_runs(args.runs_dir)
    if not runs:
        sys.exit(f"no run folder (with metrics.json) under {args.runs_dir}")
    cells = build_cells(runs)
    out = (args.output or args.runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "fig4_tables.md").write_text(make_tables(cells))
    render(cells, out / f"fig4_heatmap.{args.format}")
    n_chance = sum(c.at_chance for c in cells)
    print(f"{len(runs)} runs, {len(cells)} cells ({n_chance} at chance) -> {out}")


if __name__ == "__main__":
    main()
