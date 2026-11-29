"""Dataset registry for SNN training.

To add a new dataset (worked example: datasets/synthetic_loader.py):
  1. Create src/datasets/my_loader.py with a loader function returning (train_loader, val_loader, test_loader).
  2. Add two lines here:
       from datasets.my_loader import MyLoader
       LOADER_REGISTRY["mydataset"] = MyLoader
"""

from datasets.mnist_loader import MNISTLoader
from datasets.cifar10_loader import CIFAR10Loader
from datasets.fashionmnist_loader import FashionMNISTLoader
from datasets.svhn_loader import SVHNLoader
from datasets.dvsgesture_loader import DVSGestureLoader
from datasets.nmnist_loader import NMNISTLoader
from datasets.shd_loader import SHDLoader
from datasets.dvscifar10_loader import DVSCifar10Loader
from datasets.synthetic_loader import SyntheticSpikesLoader
from datasets.neurobench_loaders import (
    SpeechCommandsLoader,
    WISDMLoader,
    PrimateReachingLoader,
    MackeyGlassLoader,
)

LOADER_REGISTRY: dict[str, callable] = {
    "mnist":           MNISTLoader,
    "cifar10":         CIFAR10Loader,
    "fashionmnist":    FashionMNISTLoader,
    "svhn":            SVHNLoader,
    "dvsgesture":      DVSGestureLoader,
    "nmnist":          NMNISTLoader,
    "shd":             SHDLoader,
    "dvscifar10":      DVSCifar10Loader,
    "synthetic_spikes": SyntheticSpikesLoader,  # worked example of a custom dataloader; no download
    "speechcommands":  SpeechCommandsLoader,
    "wisdm":           WISDMLoader,
    "primatereaching": PrimateReachingLoader,
    "mackeyglass":     MackeyGlassLoader,
}

# Class count of each classification dataset; the figure derives its chance level (1/classes) from it.
NUM_CLASSES: dict[str, int] = {
    "mnist":          10,
    "cifar10":        10,
    "fashionmnist":   10,
    "svhn":           10,
    "dvsgesture":     11,
    "nmnist":         10,
    "shd":            20,
    "dvscifar10":     10,
    "synthetic_spikes": 4,  # its default n_classes
    "speechcommands": 12,
    "wisdm":          6,
}

__all__ = ["LOADER_REGISTRY", "NUM_CLASSES"]
