"""Report for compatibility reasons (R1.5, R2.4): every unsupported combination says which declared
requirement it does not meet, before training. CPU, no data, a few seconds.

Run with ``make test-compatibility``.

Seam: ``campaign.campaign_builder`` (benchmarking and custom mode) and ``trainers.base_trainer.neuron_problem``
on the registered trainers. Net types come from the default YAMLs (``supported_net_types``, ``net_type``);
neuron models from each trainer's ``NEURONS``.
"""

import logging

import pytest

from helpers import build_campaign
from show import show

SWAP_NEURONS = {
    "r_snn_swap": {"lif": "", "ralif": "tau_a: 20.0, beta_a: 0.07, ", "rsynaptic": "alpha: 0.9, "},
    "conv_snn_swap": {"lif": "", "alif": "tau_a: 10.0, beta_a: 0.07, ", "synaptic": "alpha: 0.9, ",
                      "alpha": "alpha: 0.95, "},
}
# What the neuron-types experiment ran (tab:alternative-neurons), so these must stay declared.
RUN_IN_THE_PAPER = {
    "bptt": {"ralif", "rsynaptic", "alif", "synaptic", "alpha"},
    "ottt": {"ralif", "rsynaptic", "alif", "synaptic", "alpha"},
    "eprop": {"ralif", "rsynaptic"},
    "decolle": {"alif", "synaptic", "alpha"},
}


def _custom(tmp_path, trainer, model, dataset, model_extra=""):
    return build_campaign(tmp_path, f"""
        exp:
          trainer: {{name: {trainer}}}
          model: {{name: {model}{', ' + model_extra.rstrip(', ') if model_extra else ''}}}
          dataset: {{name: {dataset}}}
          runtime: {{epochs: 1, device: cpu}}
        """)


def test_compatibility_report(tmp_path, caplog):
    from campaign.experiment_spec import ConfigError
    from trainers import TRAINER_REGISTRY
    from trainers.base_trainer import neuron_problem

    asked = "make test-compatibility\npytest tests/test_report_compatibility.py -s"
    checks, numbers = {}, []

    # 1. Benchmarking mode: each skipped triple is logged with its reason (the dry run shows these lines).
    with caplog.at_level(logging.INFO, logger="campaign.campaign_builder"):
        specs = build_campaign(tmp_path, """
            trainers: [eprop, decolle]
            models: [r_snn, conv_snn]
            datasets: [SHD, DVSGesture]
            runtime: {epochs: 1, device: cpu}
            """, mode="benchmarking")
    ns = [r.getMessage().lower() for r in caplog.records if r.getMessage().lstrip().startswith("N/S")]
    numbers += ns
    checks["benchmarking: eprop x conv_snn skipped, reason names eprop's net types and conv"] = any(
        "n/s eprop x conv_snn x dvsgesture: trainer 'eprop' supports net types [rec]; model 'conv_snn' is 'conv'" in m
        for m in ns)
    checks["benchmarking: decolle x conv_snn x shd skipped because SHD feeds only fc and rec"] = any(
        "n/s decolle x conv_snn x shd: dataset 'shd' feeds net types [fc, rec]; model 'conv_snn' is 'conv'" in m
        for m in ns)
    checks["benchmarking: the supported triples are still built (eprop/r_snn x 2, decolle/conv_snn x dvsgesture)"] = \
        sorted(s.name for s in specs) == ["decolle_conv_snn_dvsgesture", "eprop_r_snn_dvsgesture", "eprop_r_snn_shd"]

    # 2. Custom mode refuses an unsupported triple before training, with the same reason.
    with pytest.raises(ConfigError) as e:
        _custom(tmp_path, "eprop", "conv_snn", "DVSGesture")
    numbers.append(str(e.value).splitlines()[-1].strip())
    checks["custom: eprop on conv_snn -> ConfigError 'unsupported combination (N/S)' with the reason"] = \
        "unsupported combination (N/S): trainer 'eprop' supports net types [rec]" in str(e.value)

    # 3. Neuron models: every trainer x swap-network neuron is either declared or refused, by name.
    refused = 0
    for trainer, cls in sorted(TRAINER_REGISTRY.items()):
        for neurons in SWAP_NEURONS.values():
            for neuron in neurons:
                reason = neuron_problem(cls, neuron)
                ok = (reason is None) == (neuron in cls.NEURONS)
                if reason is not None:
                    refused += 1
                    ok = ok and f"'{neuron}'" in reason and cls.__name__ in reason
                checks.setdefault("every trainer x neuron: declared in NEURONS, or refused naming trainer and neuron", True)
                checks["every trainer x neuron: declared in NEURONS, or refused naming trainer and neuron"] &= ok
    numbers.append(f"{refused} trainer x neuron pairs refused; declared beyond LIF: "
                   + ", ".join(f"{t}: {[n for n in c.NEURONS if n != 'lif']}" for t, c in sorted(TRAINER_REGISTRY.items())
                               if len(c.NEURONS) > 1))
    checks["the neuron-types table's pairs stay declared (bptt, ottt, eprop, decolle)"] = all(
        ran <= set(TRAINER_REGISTRY[t].NEURONS) for t, ran in RUN_IN_THE_PAPER.items())
    checks["every trainer accepts LIF"] = all("lif" in c.NEURONS for c in TRAINER_REGISTRY.values())

    with pytest.raises(ConfigError) as e:
        _custom(tmp_path, "ostl", "r_snn_swap", "SHD", "neuron: rsynaptic, " + SWAP_NEURONS["r_snn_swap"]["rsynaptic"])
    numbers.append(str(e.value).splitlines()[-1].strip())
    checks["custom: ostl on r_snn_swap with rsynaptic -> ConfigError naming the neuron"] = \
        "key 'neuron': unsupported combination (N/S): trainer OSTLTrainer is written for the neuron models [lif]; " \
        "the network's hidden neuron is 'rsynaptic'" in str(e.value)
    ok = _custom(tmp_path, "eprop", "r_snn_swap", "SHD", "neuron: ralif, " + SWAP_NEURONS["r_snn_swap"]["ralif"])
    checks["custom: eprop on r_snn_swap with ralif -> builds"] = len(ok) == 1

    show("Compatibility reasons", asked, {"numbers": numbers}, checks)
