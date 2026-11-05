"""Report for FW12: snntorch and tonic are pinned the same everywhere and recorded with each run.

Run with ``make test-pinned-versions``. CPU only, no download.
"""

import importlib.metadata as md
import re
import tomllib
from pathlib import Path

import yaml

from campaign.results import TRACKED_PACKAGES
from show import seed, show

ROOT = Path(__file__).resolve().parent.parent
PACKAGES = TRACKED_PACKAGES


def _pin(lines, package):
    """Return the version of an exact pin ``package==X`` found in ``lines``, else None."""
    for line in lines:
        m = re.match(
            rf"\s*{package}\s*==\s*([\w.]+)\s*(#.*)?$", line.split("#")[0].strip() + " "
        )
        if m:
            return m.group(1)
    return None


def _pins():
    requirements = (ROOT / "requirements.txt").read_text().splitlines()
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"][
        "dependencies"
    ]
    container = [
        re.split(r"pip3? install", line, maxsplit=1)[1]
        .replace("--no-cache-dir", "")
        .replace('"', "")
        .strip()
        for line in (ROOT / "src" / "snn-training-benchmarking.def")
        .read_text()
        .splitlines()
        if re.search(r"pip3? install", line)
    ]
    return {
        "requirements.txt": {p: _pin(requirements, p) for p in PACKAGES},
        "pyproject.toml": {p: _pin(pyproject, p) for p in PACKAGES},
        "container .def": {p: _pin(container, p) for p in PACKAGES},
    }


def test_pinned_versions_report(tmp_campaign, tmp_path):
    seed(0)
    from campaign.results import save_experiment_config

    asked = "make test-pinned-versions\npytest tests/test_report_pinned_versions.py -s"

    pins = _pins()
    installed = {p: md.version(p) for p in PACKAGES}

    spec = tmp_campaign("""
        pinned:
          trainer: {name: bptt}
          model: {name: fc_snn}
          dataset: {name: MNIST, T: 4}
          runtime: {epochs: 1, device: cpu, seed: 0}
        """)[0]
    save_experiment_config(tmp_path, spec)
    saved = yaml.safe_load((tmp_path / "config.yaml").read_text())["pinned"]

    one_exact = {p: {f: pins[f][p] for f in pins} for p in PACKAGES}
    agree = all(
        None not in v.values() and len(set(v.values())) == 1 for v in one_exact.values()
    )
    matches = all(installed[p] == one_exact[p]["requirements.txt"] for p in PACKAGES)
    recorded = all(
        installed[p] in (saved.get("runtime", {}).get(f"{p}_version"),)
        for p in PACKAGES
    )

    show(
        "pinned versions",
        asked,
        {
            "in": [
                f"{f:<17}" + "  ".join(f"{p}=={pins[f][p]}" for p in PACKAGES)
                for f in pins
            ],
            "out": [
                "installed        "
                + "  ".join(f"{p}=={installed[p]}" for p in PACKAGES),
                "saved config     " + ("runtime: " + str(saved.get("runtime"))),
            ],
        },
        {
            "snntorch and tonic in requirements / pyproject / container: one exact version each, the same in all three files": agree,
            "installed versions match the pins": matches,
            "a saved run config contains the snntorch and tonic versions": recorded,
        },
    )
