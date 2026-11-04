"""Fixed, stratified validation split carved from the training set (FW3, D13).

Every loader returns ``(train, validation, test)``. The validation samples are chosen once per
dataset, per class, with a generator seeded by the constant ``VALIDATION_SPLIT_SEED``. They do not
depend on the run seed, so every trial and every seed is selected and compared on the same samples.

Size per dataset: the most standard split in the literature, or 10 percent of train where the
literature gives none. Sources, one per dataset (the choice lives in ``VALIDATION_POLICY``):

- MNIST        5,000 of the 60,000 training images. The default ``validation_size=5000`` of
               TensorFlow's ``input_data.read_data_sets`` (the MNIST tutorial split, 55k / 5k / 10k).
- CIFAR-10     5,000 of 50,000, 500 per class: the 45k / 5k train / validation split of He et al.,
               "Deep Residual Learning for Image Recognition", CVPR 2016, Sec. 4.2.
- SVHN         400 images per class of the 73,257 training images: the validation set of Sermanet,
               Chintala and LeCun, "Convolutional neural networks applied to house numbers digit
               classification", ICPR 2012 (400 per class from train and 200 per class from extra;
               the extra set is not used here, so only the train part is taken).
- SHD          20 percent of train: the convention of the SHD literature for tuning on the 8,156
               training recordings (the dataset paper, Cramer et al., IEEE TNNLS 2020, gives only
               train and test). Not an official protocol.
- Fashion-MNIST, N-MNIST, DVSGesture, DVS-CIFAR10
               no published validation split (Xiao et al. 2017; Orchard et al. 2015; Amir et al.
               2017; Li et al. 2017 give train and test only): the default, 10 percent of train,
               stratified. DVS-CIFAR10 lists its validation recordings in the split file.
- Speech Commands uses the validation list that ships with the dataset (Warden 2018).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset

from datasets.rate import time_major_collate

# Any constant works; it is not the run seed on purpose.
VALIDATION_SPLIT_SEED = 1234

DEFAULT_FRACTION = 0.1

# name -> {"fraction": f} (share of every class) or {"per_class": n} (n samples of every class)
VALIDATION_POLICY: dict[str, dict] = {
    "mnist": {"fraction": 5000 / 60000},
    "cifar10": {"per_class": 500},
    "svhn": {"per_class": 400},
    "shd": {"fraction": 0.2},
    "fashionmnist": {"fraction": DEFAULT_FRACTION},
    "nmnist": {"fraction": DEFAULT_FRACTION},
    "dvsgesture": {"fraction": DEFAULT_FRACTION},
    "dvscifar10": {"fraction": DEFAULT_FRACTION},
}


def stratified_split(
    labels: Sequence[int],
    *,
    fraction: float | None = None,
    per_class: int | None = None,
    seed: int = VALIDATION_SPLIT_SEED,
) -> tuple[list[int], list[int]]:
    """Return ``(train_indices, validation_indices)`` into ``labels``, both sorted.

    Per class, ``per_class`` samples (or ``round(fraction * class size)``, at least 1 and leaving at
    least 1) go to validation, picked by a generator seeded with ``seed``. The result depends only on
    the labels and the arguments.
    """
    if (fraction is None) == (per_class is None):
        raise ValueError("give exactly one of fraction and per_class")
    labels = np.asarray(labels).reshape(-1)
    rng = np.random.default_rng(seed)
    val: list[int] = []
    for c in sorted(set(labels.tolist())):
        idx = np.flatnonzero(labels == c)
        n_val = per_class if per_class is not None else int(math.floor(fraction * len(idx) + 0.5))
        n_val = min(max(n_val, 1), len(idx) - 1) if len(idx) > 1 else 0
        val += rng.permutation(idx)[:n_val].tolist()
    val_set = set(val)
    train = [i for i in range(len(labels)) if i not in val_set]
    return train, sorted(val)


def policy_split(name: str, labels: Sequence[int], val_fraction: float | None = None):
    """Split for dataset ``name``: its entry in ``VALIDATION_POLICY``, or ``val_fraction`` if given."""
    spec = {"fraction": val_fraction} if val_fraction is not None else VALIDATION_POLICY[name]
    return stratified_split(labels, **spec)


def eval_loader(dataset: Dataset, batch_size: int, num_workers: int, pin_memory: bool,
                worker_init_fn=None, generator=None) -> DataLoader:
    """Loader for validation (and test): no shuffle, time-major batches."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
        worker_init_fn=worker_init_fn,
        persistent_workers=(num_workers > 0),
        collate_fn=time_major_collate,
    )


def subsets(train_ds: Dataset, val_ds: Dataset, labels: Sequence[int], name: str,
            val_fraction: float | None = None) -> tuple[Subset, Subset]:
    """``(train_subset, validation_subset)``. ``val_ds`` is the same training data, built with the
    evaluation transform (no augmentation), so validation is encoded as test is."""
    train_idx, val_idx = policy_split(name, labels, val_fraction)
    return Subset(train_ds, train_idx), Subset(val_ds, val_idx)
