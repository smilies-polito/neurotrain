# Archive

Configs the sweep skips. `vgg9/tp_vgg9v1_*.yaml`: since FW1 the v1 overrides apply (`use_tp_pool: false`), which gives a leaky-integrator head sized for the TP pooling, so it cannot run (N9). These configs now fail the build-time guard in `src/campaign/config_check.py` (TP + VGG9 needs `head_type: leaky_integrator` and `use_tp_pool: true`) with a `ConfigError`.
