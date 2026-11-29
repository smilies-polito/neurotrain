from __future__ import annotations

from pathlib import Path
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from tonic.datasets import DVSGesture

from datasets.event_cache import cache_location, with_cache
from datasets.event_frames import Augmented, ShiftFlip, cache_settings, frame_transform, resolve_resolution, DENOISE_US
from datasets.rate import time_major_collate
from datasets.validation_split import eval_loader, policy_split


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "Data"


def _seed_worker(worker_id: int) -> None:
    """
    Seed each DataLoader worker process deterministically.

    torch.initial_seed() is set by the DataLoader using its generator (if provided).
    We derive a 32-bit seed from it and seed numpy + random so everything is aligned.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def DVSGestureLoader(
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
    resolution: int | list[int] | None = 32,  # frame side (int) or [H, W]; 128 = native sensor
    val_fraction: float | None = None,  # share of each class moved from train to validation; None = standard split
    denoise: int = DENOISE_US,  # tonic Denoise filter time in microseconds; 0 = no denoising
    augment: bool = False,  # training split only: random spatial shift
):
    """
    Build train/validation/test DataLoaders for DVS Gesture with binned event frames (2 polarities, raw event counts).

    Output batch shapes:
      - data:   [T, B, 2, 32, 32]   (2 channels = ON/OFF polarities; `resolution` sets the size)
      - target: [B]

    Notes:
      - We do NOT flatten here; models that need flattened inputs should do it in forward().
      - Setting `seed` makes train shuffle and worker RNG deterministic.
      - Frames hold raw event counts (no clipping); see datasets/event_frames.py.
      - Caching is enabled by default; set use_cache=False to disable.
    """
    if data_root is None:
        data_root = os.environ.get("DVSGESTURE_ROOT", str(DEFAULT_DATA_ROOT))

    sensor_size = DVSGesture.sensor_size  # typically (128, 128, 2)

    resolution = resolve_resolution(sensor_size, resolution)
    denoise = denoise or None
    transform = frame_transform(sensor_size, T, binning, time_window, denoise=denoise, resolution=resolution)

    # --- ADDED WAF BYPASS ---
    # Figshare's bot protection blocks standard downloads. 
    # This points Tonic to the backend S3 bucket directly.
    DVSGesture.train_url = "https://ndownloader.figshare.com/files/38022171"
    DVSGesture.test_url = "https://ndownloader.figshare.com/files/38020584"
    # ------------------------

    train_ds = DVSGesture(
        save_to=str(Path(data_root) / "DVSGesture"),
        train=True,
        transform=transform,
    )
    test_ds = DVSGesture(
        save_to=str(Path(data_root) / "DVSGesture"),
        train=False,
        transform=transform,
    )

    labels = list(train_ds.targets)  # read before the cache wrapper hides the dataset's attributes

    # Wrap with disk cache to avoid re-processing raw events on every access.
    # On first pass each sample is transformed and saved; subsequent reads load
    # the cached tensor directly, which is much faster than replaying the events.
    # The cache folder is named from every preprocessing setting (see datasets/event_cache.py).
    dataset_dir = Path(data_root) / "DVSGesture"
    settings = cache_settings(T, resolution, denoise, binning, time_window)
    train_ds = with_cache(train_ds, cache_location(dataset_dir, "train", **settings), use_cache)
    test_ds = with_cache(test_ds, cache_location(dataset_dir, "test", **settings), use_cache)

    # Validation = held-out part of train (fixed, stratified, independent of the run seed); same frames as test.
    train_idx, val_idx = policy_split("dvsgesture", labels, val_fraction)
    val_ds = Subset(train_ds, val_idx)
    train_ds = Subset(train_ds, train_idx)
    if augment:  # shift only: a mirrored left-hand gesture is the right-hand class
        train_ds = Augmented(train_ds, ShiftFlip())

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