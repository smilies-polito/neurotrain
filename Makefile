# make test: run every test, reports included.
# make test-<name>: run one report, tests/test_report_<name>.py (hyphens in <name> become underscores) (e.g. make test-scaffold).
# make test-<name>: run one report, tests/test_report_<name>.py, dashes in <name> read as underscores
#   (e.g. make test-scaffold; make test-strict-constructors runs test_report_strict_constructors.py).
# make test-<name>: run one report, tests/test_report_<name>.py, dashes in <name> become underscores (e.g. make test-scaffold).
#
# RUN is the command that enters the environment. Override it per machine:
#   laptop venv (default)    make test
#   system python / already inside the env    make test RUN=
#   HPC container            make test RUN="apptainer exec --nv snn-training-benchmarking.sif"
RUN ?= .venv/bin/

.PHONY: test
test:
	$(RUN)python -m pytest tests -q -s

test-%:
	$(RUN)python -m pytest tests/test_report_$(subst -,_,$*).py -q -s
