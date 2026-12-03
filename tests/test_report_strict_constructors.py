"""Report for FW2a, strict constructors: every registered trainer, network and loader refuses an
argument it doesn't have, instead of dropping it. CPU only, a few seconds.

Run with ``make test-strict-constructors``.
"""

import inspect

import pytest

from progress import track
from show import seed, show

BAD = "not_a_key"

# Minimal valid arguments per network (the registry name is the key).
_NET_ARGS = {
    "fc_snn": dict(in_shape=(20,), num_classes=4, hidden_sizes=[8]),
    "r_snn": dict(in_shape=(20,), num_classes=4, hidden_sizes=[8]),
    "conv_snn": dict(in_shape=(1, 8, 8), num_classes=4),
    "r_snn_swap": dict(in_shape=(20,), num_classes=4, hidden_sizes=[8]),
    "conv_snn_swap": dict(in_shape=(1, 8, 8), num_classes=4),
    "vgg9": dict(
        in_channels=1, num_classes=4, input_shape=(1, 8, 8), head_type="global_linear"
    ),
}


def _registries():
    from datasets import LOADER_REGISTRY
    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    return TRAINER_REGISTRY, NETWORK_REGISTRY, LOADER_REGISTRY


def _network_for(trainer: str):
    """A tiny network the trainer accepts: E-prop wants a recurrent one, E-prop Conv a conv one, TP an integrator readout."""
    from networks import NETWORK_REGISTRY

    if trainer == "eprop":
        return NETWORK_REGISTRY["r_snn"](**_NET_ARGS["r_snn"])
    if trainer == "tp":
        return NETWORK_REGISTRY["fc_snn"](**_NET_ARGS["fc_snn"])
    if trainer == "eprop_conv":
        return NETWORK_REGISTRY["conv_snn"](in_shape=(1, 4, 5), num_classes=4, channels=[4], kernel_sizes=[3],
                                            pool_sizes=[2], paddings=[1])
    return NETWORK_REGISTRY["fc_snn"](**_NET_ARGS["fc_snn"])


def _raises_type_error_naming_bad_key(build) -> bool:
    try:
        build()
    except TypeError as e:
        return BAD in str(e)
    return False


def _takes_var_keyword(obj) -> bool:
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        for p in inspect.signature(obj).parameters.values()
    )


def test_trainers_reject_unknown_key():
    """A trainer built with an argument it doesn't have raises a TypeError naming it."""
    trainers, _, _ = _registries()
    for name, cls in trainers.items():
        net = _network_for(name)
        with pytest.raises(TypeError, match=BAD):
            cls(network=net, lr=1e-3, batch_size=4, **{BAD: 1})


def test_networks_reject_unknown_key():
    """A network (including vgg9) built with an argument it doesn't have raises a TypeError naming it."""
    _, networks, _ = _registries()
    for name, make in networks.items():
        with pytest.raises(TypeError, match=BAD):
            make(**_NET_ARGS[name], **{BAD: 1})


def test_trainers_build_with_contract_arguments_only():
    """The shared trainer contract is network, lr, batch_size: every trainer builds from those alone."""
    trainers, _, _ = _registries()
    for name, cls in trainers.items():
        net = _network_for(name)
        cls(network=net, lr=1e-3, batch_size=4)


def test_trainers_accept_the_seed_argument():
    """Every trainer takes ``seed`` (those that do not use it ignore it)."""
    trainers, _, _ = _registries()
    for name, cls in trainers.items():
        cls(network=_network_for(name), lr=1e-3, batch_size=4, seed=7)


def test_osttp_feedback_matrices_follow_the_contract_seed():
    """seed=42 (and seed=None) reproduce the B_l the old feedback_seed=42 gave; another seed differs.

    Reference values were computed from the trainer at 2a530ae with feedback_seed=42.
    """
    import torch

    from networks import NETWORK_REGISTRY
    from trainers import TRAINER_REGISTRY

    def fb(**kw):
        net = NETWORK_REGISTRY["fc_snn"](**_NET_ARGS["fc_snn"])
        t = TRAINER_REGISTRY["osttp"](network=net, lr=1e-3, batch_size=4, **kw)
        t._ensure_feedback("cpu", torch.float32)
        return t._fb_0

    first5 = [0.9634576439857483, 0.7436420321464539, 0.4503585994243622,
              -1.0527604818344116, 0.3392092287540436]
    for b in (fb(seed=42), fb(seed=None), fb()):
        assert tuple(b.shape) == (4, 8)
        assert b.flatten()[:5].tolist() == pytest.approx(first5, abs=1e-7)
        assert float(b.sum()) == pytest.approx(3.4890098571777344, abs=1e-5)
    assert not torch.equal(fb(seed=1), fb(seed=42))


def test_no_registered_callable_takes_var_keyword():
    """No registered trainer, network or loader has ``**kwargs`` in its signature."""
    trainers, networks, loaders = _registries()
    offenders = [
        f"{kind}:{name}"
        for kind, reg in (
            ("trainer", trainers),
            ("network", networks),
            ("loader", loaders),
        )
        for name, obj in reg.items()
        if _takes_var_keyword(obj)
    ]
    assert not offenders, f"callables that swallow unknown keys: {offenders}"


def test_report_strict_constructors():
    seed(0)
    trainers, networks, loaders = _registries()
    trainer_rows, trainer_ok = [], {}
    for name, cls in track(trainers.items(), label="trainers", total=len(trainers)):
        net = _network_for(name)
        bad_ok = _raises_type_error_naming_bad_key(
            lambda: cls(network=net, lr=1e-3, batch_size=4, **{BAD: 1})
        )
        try:
            cls(network=net, lr=1e-3, batch_size=4)
            builds = True
        except Exception as e:  # noqa: BLE001
            builds = False
            trainer_rows.append(f"{name:10s} build FAILED: {type(e).__name__}: {e}")
        trainer_ok[name] = (bad_ok, builds)
        trainer_rows.append(
            f"{name:10s} extra key -> {'TypeError' if bad_ok else 'NOT REJECTED'}   "
            f"network/lr/batch_size only -> {'builds' if builds else 'FAILS'}"
        )

    net_rows, net_ok = [], {}
    for name, make in networks.items():
        net_ok[name] = _raises_type_error_naming_bad_key(
            lambda: make(**_NET_ARGS[name], **{BAD: 1})
        )
        net_rows.append(
            f"{name:10s} extra key -> {'TypeError' if net_ok[name] else 'NOT REJECTED'}"
        )

    swallowers = [
        f"{kind}:{name}"
        for kind, reg in (
            ("trainer", trainers),
            ("network", networks),
            ("loader", loaders),
        )
        for name, obj in reg.items()
        if _takes_var_keyword(obj)
    ]
    n_callables = len(trainers) + len(networks) + len(loaders)

    show(
        "strict constructors",
        f"make test-strict-constructors\nbuild every registered trainer and network with an extra key '{BAD}'",
        {
            "in": [
                f"trainers  {', '.join(trainers)}",
                f"networks  {', '.join(networks)}",
                f"loaders   {len(loaders)} registered",
            ],
            "through": trainer_rows + net_rows,
            "numbers": [
                f"callables checked {n_callables} · with **kwargs {len(swallowers)}"
            ],
        },
        {
            f"each trainer, built with an extra key '{BAD}': TypeError naming the key": all(
                b for b, _ in trainer_ok.values()
            ),
            "each network (incl. vgg9), built with an extra key: TypeError naming the key": all(
                net_ok.values()
            ),
            "signatures of every registered trainer, network, loader: none accepts **kwargs": not swallowers,
            "each trainer, built with network / lr / batch_size only: builds": all(
                o for _, o in trainer_ok.values()
            ),
        },
    )
