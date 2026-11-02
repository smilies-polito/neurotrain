"""Shared disk-cache location for the event datasets (DVSGesture, DVS-CIFAR10, NMNIST, SHD).

The cache folder name is built from every preprocessing setting, so frames built with other settings
are never read. Later tickets add their settings (counts, fixed delta, SHD bins) through ``**extra``.
"""

from __future__ import annotations

from pathlib import Path

from tonic import DiskCachedDataset

# Bump whenever the framing code changes (denoise, downsample, framing, post-processing): old cache
# folders then stop matching and are rebuilt. Folders from older versions are left on disk.
PREPROCESSING_VERSION = 1


def _fmt(value) -> str:
    if value is None:
        return "none"
    if isinstance(value, (tuple, list)):
        return "x".join(_fmt(v) for v in value)
    return str(value)


def cache_location(
    dataset_dir: str | Path,
    split: str,
    T: int,
    binning: str,
    resolution: tuple[int, int] | None,
    denoise: int | None,
    version: int = PREPROCESSING_VERSION,
    **extra,
) -> Path:
    """Cache folder for one set of preprocessing settings, under ``<dataset_dir>/cache``.

    split: "train", "test", or "all" (DVS-CIFAR10 caches before splitting).
    binning: how events become frames, e.g. "n_time_bins" (T frames per sample).
    resolution: frame size (H, W) after downsampling, None for the native size.
    denoise: denoise filter time in microseconds, None for no denoising.
    extra: further settings of the framing; each changes the folder.
    """
    parts = [split, f"T{T}", binning, f"res{_fmt(resolution)}", f"dn{_fmt(denoise)}"]
    parts += [f"{k}{_fmt(v)}" for k, v in sorted(extra.items())]
    parts.append(f"v{version}")
    return Path(dataset_dir) / "cache" / "_".join(parts)


def with_cache(dataset, location: Path, use_cache: bool = True):
    """Wrap ``dataset`` in a disk cache at ``location``; return it unchanged when the cache is off."""
    if not use_cache:
        return dataset
    return DiskCachedDataset(dataset, cache_path=str(location))
