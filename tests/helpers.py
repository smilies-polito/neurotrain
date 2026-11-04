"""Shared test helpers: YAML-to-campaign, a tiny synthetic loader, and a fake Optuna trial."""

import textwrap
from pathlib import Path

import torch


def write_yaml(tmp_dir: Path, text: str, name: str = "config.yaml") -> Path:
    """Write ``text`` (dedented) to ``tmp_dir/name`` and return the path."""
    path = Path(tmp_dir) / name
    path.write_text(textwrap.dedent(text))
    return path


def build_campaign(tmp_dir: Path, text: str, mode: str = "custom"):
    """Write ``text`` as a YAML in ``tmp_dir`` and build the campaign: a list of ExperimentSpec."""
    from campaign.campaign_builder import from_benchmarking, from_custom

    path = write_yaml(tmp_dir, text)
    return (from_custom if mode == "custom" else from_benchmarking)(path)


def synthetic_loader(n_batches: int = 3, n_features: int = 20, n_classes: int = 4):
    """Return a loader factory with the dataset-registry signature: ``(batch_size, T, **kw) -> (train, validation, test)``.

    Batches are random, CPU, time-major: data ``[T, B, n_features]``, target ``[B]``.
    """

    def loader(batch_size: int = 4, T: int = 5, **_ignored):
        g = torch.Generator().manual_seed(0)

        def make():
            return [
                (
                    (torch.rand(T, batch_size, n_features, generator=g) < 0.3).float(),
                    torch.randint(0, n_classes, (batch_size,), generator=g),
                )
                for _ in range(n_batches)
            ]

        return make(), make(), make()

    return loader


class FakeTrial:
    """Stands in for an ``optuna.Trial``.

    mode "prune": ``should_prune()`` is True once a step >= ``after`` was reported.
    mode "raise": ``report()`` raises RuntimeError at step >= ``after``.
    mode None: never prunes, never raises. ``suggest_*`` return the lower bound / first choice.
    """

    def __init__(self, mode: str | None = None, after: int = 0):
        self.mode, self.after = mode, after
        self.reports: list[tuple[int, float]] = []
        self.number = 0
        self.params: dict = {}

    def report(self, value, step):
        self.reports.append((step, value))
        if self.mode == "raise" and step >= self.after:
            raise RuntimeError("fake trial: asked to raise")

    def should_prune(self) -> bool:
        return self.mode == "prune" and any(s >= self.after for s, _ in self.reports)

    def _store(self, name, value):
        self.params[name] = value
        return value

    def suggest_float(self, name, low, high, **_kw):
        return self._store(name, low)

    def suggest_int(self, name, low, high, **_kw):
        return self._store(name, low)

    def suggest_categorical(self, name, choices):
        return self._store(name, choices[0])
