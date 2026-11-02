"""Component reports for ``make test-<component>``: one sample followed through a component.

Sections in order: asked, in, through, out, numbers, checks (see the human-check skill).
"""

import random

from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

SPARK = "▁▂▃▄▅▆▇█"
PAD = (1, 2)  # blank line above and below, two spaces at the sides: easy to scan


def seed(n: int = 0) -> None:
    """Fix every random generator so each run shows the same sample and the same numbers."""
    random.seed(n)
    try:
        import numpy as np

        np.random.seed(n)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(n)
    except ImportError:
        pass


def sparkline(values, width: int = 60) -> str:
    """One line of block characters for a 1-D signal [time], downsampled to ``width`` points."""
    v = [float(x) for x in values][:: max(1, len(values) // width)][:width]
    lo, span = min(v), (max(v) - min(v)) or 1.0
    return "".join(SPARK[int((x - lo) / span * (len(SPARK) - 1))] for x in v)


def _shape(o) -> str:
    """Shape of a layer output: a tensor, or a tuple of them (e.g. spikes and membrane)."""
    if hasattr(o, "shape"):
        return str(list(o.shape))
    if isinstance(o, (tuple, list)):
        return ", ".join(_shape(e) for e in o)
    return type(o).__name__


def layer_table(model, x) -> Table:
    """Output shape and parameter count of every leaf layer, from one forward pass on ``x``."""
    import torch

    rows, hooks = {}, []

    def record(name):
        def hook(
            m, inputs, output
        ):  # returns None: a returned value would replace the layer's output
            rows.setdefault(
                name,
                (
                    type(m).__name__,
                    _shape(output),
                    sum(p.numel() for p in m.parameters()),
                ),
            )

        return hook

    for name, m in model.named_modules():
        if not list(
            m.children()
        ):  # leaf layers only; first call kept when a layer runs per time step
            hooks.append(m.register_forward_hook(record(name)))
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    table = Table("layer", "type", "output shape", "params")
    for name, (kind, shape, n) in rows.items():
        table.add_row(name, kind, shape, f"{n:,}")
    return table


def show(component: str, asked: str, sections: dict, checks: dict[str, bool]) -> None:
    """Print the report, then fail the test if a check failed.

    asked: the command and its inputs. sections: title -> list of strings or rich renderables, in the
    order in, through, out, numbers. checks: "What I'll see" line -> True/False. Run pytest with -s.
    """
    console = Console()
    console.print()
    console.print(
        Panel(
            Text(asked),
            title=f"{component}: asked",
            title_align="left",
            border_style="yellow",
            padding=PAD,
        )
    )
    for title, parts in sections.items():
        # Text(): rich would otherwise read "[window, time]" as markup and drop it.
        body = Group(*[Text(p) if isinstance(p, str) else p for p in parts])
        console.print(
            Panel(
                body,
                title=f"{component}: {title}",
                title_align="left",
                border_style="cyan",
                padding=PAD,
            )
        )
    lines = Text()
    for name, ok in checks.items():
        lines.append(
            "PASS " if ok else "FAIL ", style="bold green" if ok else "bold red"
        )
        lines.append(name + "\n\n")
    lines.rstrip()
    console.print(
        Panel(
            lines,
            title=f"{component}: checks",
            title_align="left",
            border_style="green" if all(checks.values()) else "red",
            padding=PAD,
        )
    )
    failed = [n for n, ok in checks.items() if not ok]
    assert not failed, f"failed checks: {failed}"
