"""Shared test setup: import paths, fixtures, and the suite-wide progress bar.

Fixtures
  tmp_campaign(yaml_text, mode="custom")  -> list[ExperimentSpec], built from a YAML in a temp dir
  synthetic_dataset                       -> registry name of a tiny CPU loader (removed after the test)
  fake_trial(mode=None, after=0)          -> FakeTrial that can prune or raise
Suite bar: one line per finished test, ``n/total · ~N s left``. Time left comes from each test's
duration in the previous run (pytest cache); the first run shows a count only.
"""

import sys
import time
from pathlib import Path

import pytest
from rich.console import Console

_TESTS = Path(__file__).resolve().parent
_SRC = _TESTS.parent / "src"
for p in (_SRC, _TESTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from helpers import FakeTrial, build_campaign, synthetic_loader  # noqa: E402

_CACHE_KEY = "neurotrain/durations"
SYNTHETIC_NAME = "synthetic"


@pytest.fixture
def tmp_campaign(tmp_path):
    """Call with YAML text; returns the list of specs the campaign builder produces."""
    return lambda text, mode="custom": build_campaign(tmp_path, text, mode)


@pytest.fixture
def synthetic_dataset():
    """Register a tiny CPU loader in the dataset registry for this test only; yields its name."""
    from datasets import LOADER_REGISTRY

    LOADER_REGISTRY[SYNTHETIC_NAME] = synthetic_loader()
    yield SYNTHETIC_NAME
    LOADER_REGISTRY.pop(SYNTHETIC_NAME, None)


@pytest.fixture
def fake_trial():
    """Factory: ``fake_trial("prune", after=1)`` or ``fake_trial("raise")`` or ``fake_trial()``."""
    return lambda mode=None, after=0: FakeTrial(mode, after)


# ── suite-wide bar ───────────────────────────────────────────────────────────


class _SuiteBar:
    def __init__(self, items, previous):
        self.previous = previous
        self.todo = [i.nodeid for i in items]
        self.total = len(items)
        self.done = 0
        self.durations: dict = {}
        self.start = time.time()
        self.console = Console(stderr=True)

    def finish(self, nodeid, duration):
        self.durations[nodeid] = duration
        self.todo = [n for n in self.todo if n != nodeid]
        self.done += 1
        self.console.print("\n" + self.line())

    def line(self) -> str:
        width = 26
        filled = int(width * self.done / max(1, self.total))
        bar = (
            "[green]"
            + "━" * filled
            + "[/green][dim]"
            + "━" * (width - filled)
            + "[/dim]"
        )
        text = f"tests {bar} {self.done}/{self.total}"
        known = [self.previous[n] for n in self.todo if n in self.previous]
        if self.previous and (known or not self.todo):
            text += f" · ~{sum(known):.0f} s left"
        return text


def pytest_collection_finish(session):
    session.config._suite_bar = _SuiteBar(
        session.items, session.config.cache.get(_CACHE_KEY, {})
    )


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_protocol(item, nextitem):
    start = time.time()
    yield
    bar = getattr(item.config, "_suite_bar", None)
    if bar:
        bar.finish(item.nodeid, time.time() - start)


def pytest_sessionfinish(session):
    bar = getattr(session.config, "_suite_bar", None)
    if bar and bar.durations:
        session.config.cache.set(_CACHE_KEY, {**bar.previous, **bar.durations})
