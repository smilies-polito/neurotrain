"""Shared frame builder for the DVS and NMNIST loaders: denoise, then frame, raw event counts.

Frames hold the number of events per time bin, polarity and pixel. Nothing is clipped, logged or
normalised (what SpikingJelly and tonic feed). By default a sample is cut into T bins; with
``binning="time_window"`` each bin lasts ``time_window`` microseconds instead (fixed delta), so the
number of frames then follows the recording length.
"""

from __future__ import annotations

import numpy as np
import torch
from tonic import transforms as tonic_transforms

BINNINGS = ("n_time_bins", "time_window")
DENOISE_US = 10000


def resolve_resolution(sensor_size, resolution=None) -> tuple[int, int]:
    """(H, W) the frames will have: ``resolution`` as an int (square) or [H, W]; None keeps the sensor's own."""
    native = (sensor_size[1], sensor_size[0])
    if resolution is None:
        return native
    hw = (int(resolution), int(resolution)) if isinstance(resolution, (int, np.integer)) else tuple(int(r) for r in resolution)
    if len(hw) != 2 or min(hw) <= 0:
        raise ValueError(f"resolution must be a positive int or [H, W], got {resolution!r}")
    if hw[0] > native[0] or hw[1] > native[1]:
        raise ValueError(f"resolution {hw} is larger than the sensor {native}; events can only be downsampled")
    return hw


def check_binning(binning: str, time_window: int | None) -> None:
    if binning not in BINNINGS:
        raise ValueError(f"unknown binning {binning!r}; expected one of {BINNINGS}")
    if binning == "time_window" and (time_window is None or time_window <= 0):
        raise ValueError("binning 'time_window' needs a positive time_window (microseconds)")
    if binning == "n_time_bins" and time_window is not None:
        raise ValueError("time_window is only used with binning 'time_window'")


class _FramesInTBins:
    """Cut a recording into exactly T equal bins that together hold every event.

    tonic's ``n_time_bins`` floors the bin length and so drops the events at the very end of the
    recording; here the bin length is rounded up and tonic's fixed-window framing is used instead.
    """

    def __init__(self, sensor_size, T: int):
        self.sensor_size, self.T = sensor_size, T

    def __call__(self, events):
        if len(events) == 0:
            h, w, p = self.sensor_size[1], self.sensor_size[0], self.sensor_size[2]
            return np.zeros((self.T, p, h, w), dtype=np.int16)
        t0, span = int(events["t"][0]), int(events["t"][-1]) - int(events["t"][0])
        width = max(1, -(-(span + 1) // self.T))
        return tonic_transforms.ToFrame(
            sensor_size=self.sensor_size, time_window=width, start_time=t0, end_time=t0 + self.T * width
        )(events)


def frame_transform(
    sensor_size,
    T: int,
    binning: str = "n_time_bins",
    time_window: int | None = None,
    denoise: int | None = DENOISE_US,
    resolution=None,
):
    """Events -> float32 tensor [frames, 2, H, W] of raw counts.

    ``resolution`` (int or [H, W]; None = the sensor's own) downsamples the events with tonic's
    ``Downsample`` after denoising and before framing, so a coarse pixel counts the events of its fine pixels.
    """
    check_binning(binning, time_window)
    h, w = resolve_resolution(sensor_size, resolution)
    steps = []
    if denoise is not None:
        steps.append(tonic_transforms.Denoise(filter_time=denoise))
    if (h, w) != (sensor_size[1], sensor_size[0]):
        steps.append(tonic_transforms.Downsample(sensor_size=tuple(sensor_size), target_size=(w, h)))
        sensor_size = (w, h, sensor_size[2])
    if binning == "n_time_bins":
        steps.append(_FramesInTBins(sensor_size, T))
    else:
        steps.append(
            tonic_transforms.ToFrame(sensor_size=sensor_size, time_window=time_window, include_incomplete=True)
        )
    steps.append(lambda frames: torch.from_numpy(np.asarray(frames)).to(torch.float32))
    return tonic_transforms.Compose(steps)


class ShiftFlip:
    """Label-preserving augmentation of one sample's frames ``[F, 2, H, W]`` (training split only).

    The whole recording moves by the same random (dy, dx), each in ``[-H // 8, H // 8]`` and
    ``[-W // 8, W // 8]``, with zeros shifted in; with ``flip`` it is also mirrored left-right with
    probability 0.5. DVS Gesture uses the shift only: a mirrored left-hand gesture is the right-hand class.
    """

    def __init__(self, flip: bool = False):
        self.flip = flip

    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        h, w = frames.shape[-2:]
        dy, dx = (int(torch.randint(-(n // 8), n // 8 + 1, ())) for n in (h, w))
        out = torch.zeros_like(frames)
        out[..., max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
            frames[..., max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
        if self.flip and bool(torch.rand(()) < 0.5):
            out = out.flip(-1)
        return out


class Augmented(torch.utils.data.Dataset):
    """``dataset`` with ``augment`` applied to each sample's input (after the frame cache)."""

    def __init__(self, dataset, augment):
        self.dataset, self.augment = dataset, augment

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return self.augment(x), y


def cache_settings(
    T: int,
    resolution,
    denoise: int | None,
    binning: str = "n_time_bins",
    time_window: int | None = None,
) -> dict:
    """Keyword settings for ``event_cache.cache_location`` (everything except the split)."""
    check_binning(binning, time_window)
    settings = dict(T=T, binning=binning, resolution=resolution, denoise=denoise)
    if binning == "time_window":
        settings["time_window"] = time_window
    return settings
