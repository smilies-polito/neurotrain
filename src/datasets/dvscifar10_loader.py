from __future__ import annotations

from pathlib import Path
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tonic.datasets import CIFAR10DVS

from datasets.event_cache import cache_location, with_cache
from datasets.event_frames import Augmented, ShiftFlip, cache_settings, frame_transform, resolve_resolution, DENOISE_US
from datasets.rate import time_major_collate
from datasets.validation_split import eval_loader


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "Data"

# Standard split: per class, recordings in numeric index order (_0, _1, ... _999, not string
# order), first 900 train / last 100 test (indices 900-999), as in SpikingJelly's CIFAR10DVS example
# (https://github.com/fangwei123456/spikingjelly) and Fang et al. 2021. datasets/validation_split.py carves the validation split from
# train in the same file: indices 810-899 of every class (10% of train; no published validation split exists).
SPLIT_FILE = Path(__file__).resolve().parent / "splits" / "dvscifar10_split.txt"


def read_split_file(path: str | Path | None = None) -> dict[str, list[str]]:
    """Read the split file: {"train": [...], "val": [...], "test": [...]} of "<class>/<file>" names, in file order."""
    split: dict[str, list[str]] = {}
    for line in Path(path or SPLIT_FILE).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            kind, name = line.split()
            split.setdefault(kind, []).append(name)
    return split


def split_indices(
    recordings: list[str], split: dict[str, list[str]]
) -> tuple[list[int], list[int], list[int]]:
    """Indices of the train, validation and test recordings in ``recordings`` (paths on disk), in split-file order.

    Raises ValueError naming recordings that are listed but missing, or on disk but not listed.
    """
    pos = {"/".join(Path(r).parts[-2:]): i for i, r in enumerate(recordings)}
    listed = set(split["train"]) | set(split["val"]) | set(split["test"])
    missing = sorted(listed - pos.keys())
    extra = sorted(pos.keys() - listed)
    if missing or extra:
        raise ValueError(
            f"DVS-CIFAR10 recordings on disk do not match {SPLIT_FILE.name}: "
            f"{len(missing)} listed but missing (first: {missing[:3]}), "
            f"{len(extra)} on disk but not listed (first: {extra[:3]})"
        )
    return [pos[n] for n in split["train"]], [pos[n] for n in split["val"]], [pos[n] for n in split["test"]]


def _seed_worker(worker_id: int) -> None:
    """
    Seed each DataLoader worker process deterministically.

    torch.initial_seed() is set by the DataLoader using its generator (if provided).
    We derive a 32-bit seed from it and seed numpy + random so everything is aligned.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# DVS-CIFAR10 (a.k.a. CIFAR10-DVS) is the neuromorphic counterpart of CIFAR-10.
# It was recorded by pointing a DVS camera at CIFAR-10 images displayed on a monitor
# while the camera was moved in smooth circles, generating ~9000 samples across 10
# classes. Each sample is a raw event stream; we bin it into T frames of shape
# [2, 48, 48] by default (ON/OFF polarities; `resolution: 128` keeps the native 128×128).
#
# NOTE: tonic does NOT split the dataset into train/test sets — all samples are in a single
# pool. The standard split (indices 0-899 train / 900-999 test per class) is read from SPLIT_FILE.
def DVSCifar10Loader(
    batch_size: int,
    T: int,
    pin_memory: bool = False,
    seed: int | None = None,
    num_workers: int = 4,
    data_root: str | Path | None = None,
    download: bool = True,  # kept for API consistency; tonic downloads as needed
    use_cache: bool = True,  # cache preprocessed frames alongside the dataset
    binning: str = "n_time_bins",  # or "time_window" (fixed delta)
    time_window: int | None = None,  # bin duration in microseconds, with binning="time_window"
    resolution: int | list[int] | None = 48,  # frame side (int) or [H, W]; 128 = native sensor
    denoise: int = DENOISE_US,  # tonic Denoise filter time in microseconds; 0 = no denoising
    augment: bool = False,  # training split only: random spatial shift and horizontal flip
):
    """
    Build train/validation/test DataLoaders for DVS-CIFAR10 (CIFAR10-DVS) with binned event frames.

    Output batch shapes:
      - data:   [T, B, 2, 48, 48]   (2 channels = ON/OFF polarities; `resolution` sets the size)
      - target: [B]

    Notes:
      - The split file lists, per class, recordings in numeric index order (validation = indices 810-899, test = indices 900-999),
        matching SpikingJelly/Fang et al.; its file names (cifar10_<class>_<index>.aedat4) were written
        from that convention and MUST be verified against the real dataset on the server
        (split_indices fails if they do not match the recordings on disk).
      - tonic's CIFAR10DVS has no official train/test split; the split is the committed file
        SPLIT_FILE, independent of `seed` and of file order on disk. `seed` only orders training.
      - We do NOT flatten here; models that need flattened inputs should do it in forward().
      - Frames hold raw event counts (no clipping); see datasets/event_frames.py.
      - Caching is enabled by default; set use_cache=False to disable.
    """
    if data_root is None:
        data_root = os.environ.get("DVSCIFAR10_ROOT", str(DEFAULT_DATA_ROOT))

    sensor_size = CIFAR10DVS.sensor_size  # (128, 128, 2)

    resolution = resolve_resolution(sensor_size, resolution)
    denoise = denoise or None
    transform = frame_transform(sensor_size, T, binning, time_window, denoise=denoise, resolution=resolution)

    # Bypass Figshare's bot protection by pointing directly to the S3 backend
    CIFAR10DVS.url = "https://ndownloader.figshare.com/files/38023437"

    full_ds = CIFAR10DVS(
        save_to=str(Path(data_root) / "DVSCIFAR10"),
        transform=transform,
    )

    # Standard split from the committed file; fails if it does not match the recordings on disk.
    train_idx, val_idx, test_idx = split_indices(full_ds.data, read_split_file())

    # Cache the whole dataset (split "all") so both subsets share it; the split does not depend on it.
    full_ds = with_cache(
        full_ds,
        cache_location(
            Path(data_root) / "DVSCIFAR10",
            "all",
            **cache_settings(T, resolution, denoise, binning, time_window),
        ),
        use_cache,
    )

    train_ds, val_ds, test_ds = (Subset(full_ds, i) for i in (train_idx, val_idx, test_idx))
    if augment:
        train_ds = Augmented(train_ds, ShiftFlip(flip=True))

    g = None
    worker_init_fn = None
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        worker_init_fn = _seed_worker

    trainloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=g,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        collate_fn=time_major_collate,
    )

    valloader = eval_loader(val_ds, batch_size, num_workers, pin_memory, worker_init_fn)

    testloader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        collate_fn=time_major_collate,
    )

    return trainloader, valloader, testloader
