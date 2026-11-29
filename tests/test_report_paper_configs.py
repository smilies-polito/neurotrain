"""Report for config/paper/: the configurations of the paper's experiments build and follow their protocol. CPU,
no training, a few seconds.

Run with ``make test-paper-configs``.

Seam: ``campaign_builder.from_custom`` / ``from_benchmarking`` on every file of ``config/paper/`` and the heatmap
search configs. That each final cell equals the configuration its archived run recorded was checked once against
the archived runs (29 Nov 2026, 227/227; see config/paper/README.md); this test keeps the files from drifting.
"""

from pathlib import Path

from show import show

PAPER = Path(__file__).resolve().parent.parent / "config" / "paper"
CONFIG = PAPER.parent
# experiment -> (cells, final epochs, final seeds, search trials, search epochs)
PROTOCOL = {
    "detailed_table": (24, 100, 5, 40, 30),
    "neuron_types": (15, 100, 5, 40, 30),
    "eprop_conv": (2, 100, 5, 40, 30),
}


def test_paper_configs_report():
    from campaign.campaign_builder import from_benchmarking, from_custom

    checks, numbers = {}, []
    for experiment, (n, epochs, seeds, trials, hpo_epochs) in PROTOCOL.items():
        final = from_custom(PAPER / experiment / "final.yaml")
        hpo = from_custom(PAPER / experiment / "hpo.yaml")
        numbers.append(f"{experiment}: {len(final)} final cells, {len(hpo)} search cells")
        checks[f"{experiment}: {n} final cells, the same {n} cells searched"] = \
            len(final) == n and sorted(s.name for s in final) == sorted(s.name for s in hpo)
        checks[f"{experiment}: finals are {seeds} seeds x {epochs} epochs, best-validation epoch, no search"] = all(
            not s.opt and s.runtime["n_seeds"] == seeds and s.runtime["epochs"] == epochs
            and s.runtime["select_best_epoch"] for s in final)
        checks[f"{experiment}: searches are {trials} trials x {hpo_epochs} epochs, journal under logs/paper/{experiment}/"] = all(
            s.opt and s.optuna["n_trials"] == trials and s.runtime["epochs"] == hpo_epochs
            and s.optuna["storage"] == f"journal:logs/paper/{experiment}/{s.name}.journal" for s in hpo)
        checks[f"{experiment}: the final measurement pass is on"] = all(s.runtime.get("metrics", True) for s in final)

    conv = from_custom(PAPER / "eprop_conv" / "final.yaml")
    checks["eprop_conv: the causal form of the paper (trace: online) on conv_snn"] = all(
        s.trainer["name"] == "eprop_conv" and s.trainer["trace"] == "online" and s.model["name"] == "conv_snn" for s in conv)

    finals = [s for f in sorted((PAPER / "heatmap").glob("final_*.yaml")) for s in from_custom(f)]
    searched = [s for f in ("heatmap_a.yaml", "heatmap_b.yaml", "heatmap_tess.yaml") for s in from_benchmarking(CONFIG / f)]
    numbers.append(f"heatmap: {len(finals)} final cells in 8 files, {len(searched)} searched cells")
    checks["heatmap: 186 final cells, exactly the cells of heatmap_a + heatmap_b + heatmap_tess"] = \
        len(finals) == 186 and sorted(s.name for s in finals) == sorted(s.name for s in searched)
    checks["heatmap: finals are 3 seeds x 20 epochs, searches 10 trials x 20 epochs"] = all(
        s.runtime["n_seeds"] == 3 and s.runtime["epochs"] == 20 for s in finals) and all(
        s.optuna["n_trials"] == 10 and s.runtime["epochs"] == 20 for s in searched)

    show("Paper configs", "make test-paper-configs\npytest tests/test_report_paper_configs.py -s", {"numbers": numbers}, checks)
