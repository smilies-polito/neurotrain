import logging
from abc import ABC, abstractmethod
from pathlib import Path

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
    cannot do raises a ``ValueError`` naming trainer and schedule; ``None`` means ``batch``, so
    a trainer must list ``batch`` in ``SCHEDULES``. Under ``batch`` the gradient estimate is
    accumulated over the whole sequence (eligibilities still computed forward in time) and one
    step follows; ``step`` is the rule's own per-time-step update, where it has one.
    One count = one weight update of the whole network (per time step or per batch), however
    many layers or optimizers it touches.
    """

    VALID_SCHEDULES = ("batch", "step")
    SCHEDULES: tuple[str, ...] = ("batch",)
    # Hidden neuron models the rule is written for: the ``neuron`` setting of the network
    # (``r_snn_swap``: lif, ralif, rsynaptic; ``conv_snn_swap``: lif, alif, synaptic, alpha). A network
    # without that setting is LIF. A trainer whose update equations assume LIF keeps the default; the
    # campaign check and experiment.py refuse any other neuron with an error naming both (R1.2).
    NEURONS: tuple[str, ...] = ("lif",)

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
            update_schedule = "batch"  # D11: one optimizer step per batch unless asked otherwise
        self.update_schedule = update_schedule
        self.update_count = 0

    def _count_update(self, n: int = 1) -> None:
        """Call once per optimizer step of the whole network."""
        self.update_count += n

    def checkpoint_state(self) -> dict | None:
        """State that belongs to the trained system besides the network's weights (D22), saved
        beside the best-epoch weights. ``None`` (default): the trainer has none. No optimizer state."""
        return None

    def load_checkpoint_state(self, state: dict) -> None:
        """Inverse of ``checkpoint_state``."""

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


def neuron_problem(trainer_cls, neuron: str) -> str | None:
    """Why ``trainer_cls`` cannot train a network whose hidden neuron is ``neuron``, or None."""
    if neuron in trainer_cls.NEURONS:
        return None
    return (f"trainer {trainer_cls.__name__} is written for the neuron models "
            f"[{', '.join(trainer_cls.NEURONS)}]; the network's hidden neuron is '{neuron}'")


TRAINER_STATE_FILE = "best_trainer_state.pt"


def trainer_state_path(weights_path) -> "Path":
    """The trainer-state file that sits beside a ``best_weights.pt`` (D22)."""
    return Path(weights_path).with_name(TRAINER_STATE_FILE)


def load_trainer_state(trainer: "BaseTrainer", weights_path) -> bool:
    """Load the state saved beside ``weights_path`` into ``trainer``. False if there is none."""
    path = trainer_state_path(weights_path)
    if not path.is_file():
        return False
    trainer.load_checkpoint_state(torch.load(path, map_location="cpu"))
    return True
