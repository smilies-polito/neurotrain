# Examples: extending NeuroTrain

Three runnable examples, one per kind of extension described in the paper (Subsection "Using and extending NeuroTrain"). Each is a custom-mode YAML; the component it demonstrates is already in `src/`, so the example shows both the code a contributor writes and how it is then used.

| Example | What it shows | Component | Run (from the repository root) |
|---|---|---|---|
| [custom_dataloader.yaml](custom_dataloader.yaml) | A new dataloader, used unchanged by existing trainers and networks | [`src/datasets/synthetic_loader.py`](../src/datasets/synthetic_loader.py) | `python3 run_exp_campaign.py --custom examples/custom_dataloader.yaml --name example_dataloader` |
| [custom_neuron_alif.yaml](custom_neuron_alif.yaml) | A custom neuron model (adaptive LIF) and how trainers declare which neurons they support | [`src/networks/neurons.py`](../src/networks/neurons.py), [`r_snn_swap.py`](../src/networks/r_snn_swap.py) | `python3 run_exp_campaign.py --custom examples/custom_neuron_alif.yaml --name example_alif` |
| [eprop_conv.yaml](eprop_conv.yaml) | A learning rule extended to a new architecture (E-prop on convolutional networks) | [`src/trainers/eprop_conv_trainer.py`](../src/trainers/eprop_conv_trainer.py) | `python3 run_exp_campaign.py --custom examples/eprop_conv.yaml --name example_eprop_conv` |

The first two use the synthetic dataset: no download, CPU, under a minute each. The third downloads MNIST (about 10 MB) and runs one epoch.

## The steps behind each example

**Custom dataloader** (`synthetic_spikes`). One loader function with explicit arguments (`batch_size`, `T`, `seed` and its own settings) that returns `(train, validation, test)` loaders of time-major batches `[T, B, ...]`; a validation split fixed independently of the run seed; a registry entry in `src/datasets/__init__.py`; a default YAML `config/default/datasets/synthetic_spikes.yaml` that declares `supported_net_types` (the network types that can consume its inputs); and a `synthetic_spikes:` section in each network YAML that should run on it (`fc_snn.yaml`, `r_snn.yaml`). The docstring of `synthetic_loader.py` lists the contract point by point.

**Custom neuron** (`ralif`). The neuron is a class (`networks.neurons.RALIF`, Bellec et al. 2020, Eqs. 8-10) that the network builds when `neuron: ralif`. Whether a trainer can use it is declared by the trainer, not assumed: `EpropTrainer.NEURONS` lists `ralif` and the trainer switches to the paper's adaptation-aware eligibility traces; BPTT differentiates through any neuron; trainers whose update equations assume LIF keep the default `NEURONS = ("lif",)` and refuse the configuration before training, naming trainer and neuron. Try `trainer: {name: ostl}` in the example to see the message.

**Extended trainer** (`eprop_conv`). A new trainer file next to the original (`eprop` still refuses `conv_snn`, so its N/S entries stay true), one registry entry in `src/trainers/__init__.py`, a default YAML `config/default/trainers/eprop_conv.yaml` with `supported_net_types: [conv]`, and a test (`tests/test_report_eprop_conv.py`) that checks the update against the paper's equations and against autograd.

## Check your own component

After writing and registering a component, check it against the contract before running an experiment:

```bash
python3 src/campaign/contract_check.py --trainer my_trainer
python3 src/campaign/contract_check.py --model my_net
python3 src/campaign/contract_check.py --dataset my_data --load   # --load builds the loaders (needs the data)
```

Then dry-run a campaign: every combination it skips is listed with the declared requirement it does not meet.

```bash
python3 run_exp_campaign.py --benchmarking config/benchmarking/my_trainer.yaml --dry-run
```

To contribute the component, see [CONTRIBUTING.md](../CONTRIBUTING.md).
