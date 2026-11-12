"""Network registry for SNN training.

To add a new network:
  1. Create src/networks/my_network.py with a class or factory function.
  2. Add two lines here:
       from networks.my_network import MyNetwork
       NETWORK_REGISTRY["my_network"] = MyNetwork
"""

from networks.fc_snn import FCSNN
from networks.r_snn import RSNN
from networks.conv_snn import ConvSNN
from networks.r_snn_swap import RSNNSwap
from networks.conv_snn_swap import ConvSNNSwap
from networks.vgg9 import vgg9

NETWORK_REGISTRY: dict[str, callable] = {
    "fc_snn":                 FCSNN,
    "r_snn":                  RSNN,
    "conv_snn":               ConvSNN,
    "vgg9":                   vgg9,
    "r_snn_swap":             RSNNSwap,
    "conv_snn_swap":          ConvSNNSwap,
}

__all__ = ["NETWORK_REGISTRY"]
