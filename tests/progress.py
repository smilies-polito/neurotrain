"""Progress helper: a rich bar with ``done/total · ~N s left``, for loops inside a test."""

from rich.console import Console
from rich.progress import BarColumn, Progress, ProgressColumn, TextColumn
from rich.text import Text


class _CountAndLeft(ProgressColumn):
    """``84/171 · ~6 s left``; the time-left number appears after the first finished step."""

    def render(self, task) -> Text:
        text = f"{int(task.completed)}/{int(task.total)}"
        if task.completed and task.elapsed:
            left = task.elapsed / task.completed * (task.total - task.completed)
            text += f" · ~{left:.0f} s left"
        return Text(text)


def track(
    iterable, label: str = "", total: int | None = None, console: Console | None = None
):
    """Yield the items of ``iterable`` while showing one bar and one time-left number.

    Pass ``total`` when the iterable has no ``len``. The finished bar stays on screen.
    """
    total = total if total is not None else len(iterable)
    progress = Progress(
        TextColumn("{task.description}"),
        BarColumn(bar_width=20),
        _CountAndLeft(),
        console=console or Console(),
        transient=False,
    )
    with progress:
        task = progress.add_task(label, total=total)
        for item in iterable:
            yield item
            progress.advance(task)
