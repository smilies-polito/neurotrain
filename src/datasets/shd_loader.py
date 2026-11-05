from __future__ import annotations

from pathlib import Path
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import h5py
from tonic import transforms as tonic_transforms
from tonic.datasets import SHD
from tonic.io import make_structured_array

from datasets.event_cache import cache_location, with_cache
from datasets.rate import time_major_collate
from datasets.validation_split import eval_loader, policy_split


class _SHDFixed(SHD):
    """Thin SHD subclass that fixes a float16 overflow bug in tonic's HSD.__getitem__.

    tonic stores spike times as float16 (seconds) and multiplies by 1e6 to get
    microseconds *while still in float16*, which overflows for any time > ~0.065 s
    (float16 max ≈ 65504).  SHD recordings last up to ~1 s, so almost all events
    are silently dropped, producing all-zero frames.

    Fix: cast times to float64 before the multiply.

    tonic stores data under ``<save_to>/<ClassName>/``, so passing the same
    ``save_to`` as the original SHD class will resolve to ``<save_to>/_SHDFixed/``.
    If the original ``SHD`` data directory exists, copy or symlink it there once;
    otherwise tonic will download the files automatically on first use.
    """

    def __getitem__(self, index):
        import os
        file = h5py.File(
            os.path.join(self.location_on_system, self.data_filename), "r"
        )
        events = make_structured_array(
            file["spikes/times"][index].astype(np.float64) * 1e6,  # cast BEFORE *1e6
            file["spikes/units"][index],
            1,
            dtype=self.dtype,
        )
        target = file["labels"][index].astype(int)
        if self.transform is not None:
            events = self.transform(events)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return events, target

    @property
    def targets(self) -> list[int]:
        """Class of every recording, read from the HDF5 file (tonic's SHD has no ``targets``)."""
        with h5py.File(os.path.join(self.location_on_system, self.data_filename), "r") as f:
            return f["labels"][:].astype(int).tolist()

    @targets.setter
    def targets(self, _value) -> None:
        # tonic >= 1.6 assigns ``self.targets = []`` in Dataset.__init__; the labels always come from the file.
        pass


DEFAULT_DATA_ROOT = Path(__file__).resolve().parent.parent / "Data"


def _seed_worker(worker_id: int) -> None:
    """
    Seed each DataLoader worker process deterministically.

    torch.initial_seed() is set by the DataLoader using its generator (if provided).
    We derive a 32-bit seed from it and seed numpy + random so everything is aligned.
    """
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# SHD (Spiking Heidelberg Digits) is a neuromorphic audio dataset for spoken-digit
# recognition. It contains utterances of digits 0–9 converted into spike trains,
# typically using 700 input channels that represent a cochlea-like auditory encoding.
# Each sample is an event sequence rather than a dense image: spikes are defined by
# neuron/channel indices and spike times over a fixed recording window (commonly 1 s).
# In practice, the data is often represented either as:
#   - sparse events: (times, units), one variable-length spike list per sample, or
#   - dense tensors after binning: [T, 700], where T is the number of time bins.
# Labels are single digit classes in the range 0–9.
def SHDLoader(
    batch_size: int,
    T: int,
    pin_memory: bool = False,
    seed: int | None = None,
    num_workers: int = 4,
    data_root: str | Path | None = None,
    download: bool = True,  # kept for API consistency; tonic downloads as needed
    use_cache: bool = True,  # cache preprocessed frames alongside the dataset
    bin_width: float = 0.01,  # seconds per bin
    duration: float = 1.0,  # seconds kept from the start of each recording
    val_fraction: float | None = None,  # share of each class moved from train to validation; None = standard split
):
    """
    Build train/validation/test DataLoaders for SHD with fixed-bin spike-count frames.

    Output batch shapes:
      - data:   [T, B, 700]
      - target: [B]

    Notes:
      - SHD samples are native spike trains over 700 cochlear channels.
      - Frames hold raw spike counts in fixed bins of `bin_width` seconds over `duration` seconds
        (Cramer et al., 2020: 10 ms bins, 1 s, T = 100). Bin k covers [k, k+1) * bin_width from
        the recording start, so absolute timing is kept.
      - Crop/pad as in the dataset paper's baseline and SpikingJelly/tonic's fixed-window framing:
        the window starts at t = 0 (start of the recording); spikes after `duration` are dropped
        (crop at the end) and shorter recordings get empty bins at the end (pad with silence).
      - T must equal duration / bin_width, otherwise a ValueError is raised.
      - Caching is enabled by default; set use_cache=False to disable.
    """
    del download

    if data_root is None:
        data_root = os.environ.get("SHD_ROOT", str(DEFAULT_DATA_ROOT))

    expected_T = round(duration / bin_width)
    if bin_width <= 0 or duration <= 0 or T != expected_T or abs(duration / bin_width - expected_T) > 1e-6:
        raise ValueError(
            f"SHD: T={T} does not equal duration / bin_width = {duration} s / {bin_width} s "
            f"= {duration / bin_width:g}; set T, bin_width and duration consistently in the dataset config"
        )

    sensor_size = SHD.sensor_size  # (700, 1, 1)

    def to_torch_and_postprocess(frames: np.ndarray) -> torch.Tensor:
        # ToFrame -> [T, 1, 700, 1] for SHD. Squeeze singleton dims to [T, 700].
        x = torch.from_numpy(frames).to(torch.float32)
        x = x.squeeze(1).squeeze(-1)
        return x

    transform = tonic_transforms.Compose(
        [
            # spike times are in microseconds; start_time/end_time crop to [0, duration)
            tonic_transforms.ToFrame(
                sensor_size=sensor_size,
                time_window=bin_width * 1e6,
                start_time=0,
                end_time=duration * 1e6,
            ),
            to_torch_and_postprocess,
        ]
    )

    train_ds = _SHDFixed(save_to=str(Path(data_root) / "SHD"), train=True, transform=transform)
    test_ds = _SHDFixed(save_to=str(Path(data_root) / "SHD"), train=False, transform=transform)

    labels = list(train_ds.targets)  # read before the cache wrapper hides the dataset's attributes

    # Wrap with disk cache to avoid re-processing raw events on every access.
    # The cache folder is named from every preprocessing setting (see datasets/event_cache.py).
    dataset_dir = Path(data_root) / "SHD"
    settings = dict(
        T=T,
        binning="time_window",
        resolution=(sensor_size[1], sensor_size[0]),
        denoise=None,
        bin_width=bin_width,
        duration=duration,
    )
    train_ds = with_cache(train_ds, cache_location(dataset_dir, "train", **settings), use_cache)
    test_ds = with_cache(test_ds, cache_location(dataset_dir, "test", **settings), use_cache)

    # Validation = held-out part of train (fixed, stratified, independent of the run seed); same frames as test.
    train_idx, val_idx = policy_split("shd", labels, val_fraction)
    val_ds = Subset(train_ds, val_idx)
    train_ds = Subset(train_ds, train_idx)

    g = None
    worker_init_fn = None
    if seed is not None:
        g = torch.Generator().manual_seed(seed)
        worker_init_fn = _seed_worker

    trainloader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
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
        generator=g,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        collate_fn=time_major_collate,
    )

    return trainloader, valloader, testloader
