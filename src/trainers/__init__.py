"""Trainer registry for SNN training.

To add a new trainer:
  1. Create src/trainers/my_trainer.py with a class inheriting BaseTrainer.
  2. Add two lines here:
       from trainers.my_trainer import MyTrainer
       TRAINER_REGISTRY["my_trainer"] = MyTrainer
"""

from trainers.base_trainer import BaseTrainer
from trainers.bptt_trainer import BPTTTrainer
from trainers.stsf_trainer import STSFTrainer
from trainers.ostl_trainer import OSTLTrainer
from trainers.osttp_trainer import OSTTPTrainer
from trainers.ottt_trainer import OTTTTrainer
from trainers.eprop_trainer import EpropTrainer
from trainers.eprop_ff_trainer import EpropFFTrainer
from trainers.eprop_conv_trainer import EpropConvTrainer
from trainers.es_d_rtrl_trainer import ESDRTRLTrainer
from trainers.etlp_trainer import ETLPTrainer
from trainers.tp_trainer import TPTrainer
from trainers.decolle_trainer import DECOLLETrainer
from trainers.tess_trainer import TESSTrainer

TRAINER_REGISTRY: dict[str, type] = {
    "bptt":     BPTTTrainer,
    "stsf":     STSFTrainer,
    "ostl":     OSTLTrainer,
    "osttp":    OSTTPTrainer,
    "ottt":     OTTTTrainer,
    "eprop":    EpropTrainer,
    "eprop_ff": EpropFFTrainer,
    "eprop_conv": EpropConvTrainer,
    "esd_rtrl": ESDRTRLTrainer,
    "etlp":     ETLPTrainer,
    "tp":       TPTrainer,
    "decolle":  DECOLLETrainer,
    "tess":     TESSTrainer,
}

__all__ = ["BaseTrainer", "TRAINER_REGISTRY"]
