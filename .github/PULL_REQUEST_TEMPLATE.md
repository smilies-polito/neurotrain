## What this adds

<!-- Trainer, network or dataloader; one or two sentences. -->

## Checklist (see CONTRIBUTING.md)

- [ ] Documentation: module docstring; for a trainer, a row in the algorithm table of README.md
- [ ] Supported configurations: declared in the default YAML (`supported_net_types` / `net_type`; `NEURONS` if not LIF only), and the combinations it cannot run, with the reason
- [ ] Runnable example: a custom-mode YAML that runs in minutes (path: )
- [ ] Small test: `tests/test_report_<name>.py` and its entry in `tests/TESTS.md`
- [ ] `python3 src/campaign/contract_check.py --<trainer|model|dataset> <name>` passes
- [ ] `make test` passes
- [ ] For a published rule: source (paper, code) and every deviation from it, with the reason

## Source and deviations

<!-- Paper / reference code, and what differs here and why. -->
