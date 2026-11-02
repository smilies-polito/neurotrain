import logging
from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class BaseTrainer(ABC, nn.Module):
    """
    Abstract Base Class for all trainers.
    Ensures that all trainers implement the required methods.

    Shared constructor contract: every trainer is built by the framework with the keyword
    arguments ``network``, ``lr``, ``batch_size`` and ``seed`` (``runtime.seed``, an optional
    ``int | None = None``) plus its own config keys, and declares them explicitly (a trainer
    that does not use ``batch_size`` or ``seed`` still accepts it). The
    config-key check (campaign.config_check) relies on this: no trainer takes ``**kwargs``.

    Update schedule (FW8): every trainer also takes ``update_schedule`` (``None``, ``"batch"`` or
    ``"step"``) and counts its optimizer steps in ``update_count`` (cumulative over the run, never
    reset by ``reset()``). ``SCHEDULES`` lists the schedules the trainer can do. Asking for one it
    cannot do raises a ``ValueError`` naming trainer and schedule; ``None`` means the default:
    ``batch`` when the trainer can do it, otherwise its only schedule (logged as a warning).
    One count = one weight update of the whole network (per time step or per batch), however
    many layers or optimizers it touches.
    """

    VALID_SCHEDULES = ("batch", "step")
    SCHEDULES: tuple[str, ...] = ("batch",)

    def _init_schedule(self, update_schedule: str | None) -> None:
        """Resolve and validate the requested schedule; start the step count at zero."""
        name = type(self).__name__
        if update_schedule is not None and update_schedule not in self.VALID_SCHEDULES:
            raise ValueError(
                f"{name}: unknown update_schedule {update_schedule!r}; "
                f"valid values are {', '.join(self.VALID_SCHEDULES)}."
            )
        can = tuple(self.SCHEDULES)
        if update_schedule is not None and update_schedule not in can:
            raise ValueError(
                f"{name} cannot do update_schedule {update_schedule!r} "
                f"(it can do: {', '.join(can)}). Refusing to fall back silently."
            )
        if update_schedule is None:
            update_schedule = "batch" if "batch" in can else can[0]
            if update_schedule != "batch":
                logging.getLogger(__name__).warning(
                    "%s updates once per %s today, not once per batch (FW8); recorded as such.",
                    name, update_schedule,
                )
        self.update_schedule = update_schedule
        self.update_count = 0

    def _count_update(self, n: int = 1) -> None:
        """Call once per optimizer step of the whole network."""
        self.update_count += n

    @abstractmethod
    def train_sample(
        self, data: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Train the model on a single sample.
        Must be implemented by subclasses.
        """
        
        ...

    @abstractmethod
    def reset(self) -> None:
        """
        Reset the trainer's state.
        Must be implemented by subclasses.
        """
        ...
