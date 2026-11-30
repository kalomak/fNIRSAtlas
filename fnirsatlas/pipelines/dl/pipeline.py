"""Shared preprocessing for chromophore-split neural classifiers."""

import torch
from sklearn.pipeline import make_pipeline

from fnirsatlas.pipelines import ChannelSplitter, StandardScalerND

from .classifier import FNIRSClassifier


def make_dl_pipeline(module, **classifier_params):
    """Create a pipeline splitting chromophores, with per-chromophore scaling.

    The classifier halves its learning rate every 20 epochs by default.

    Parameters
    ----------
    module : type of torch.nn.Module
        Neural architecture returning class logits.
    **classifier_params : dict
        Parameters forwarded to FNIRSClassifier.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Splitter, scaler and FNIRSClassifier.
    """
    params = {
        "device": "auto",
        "scheduler": torch.optim.lr_scheduler.StepLR,
        "scheduler__step_size": 20,
        "scheduler__gamma": 0.5,
        **classifier_params,
    }
    return make_pipeline(
        ChannelSplitter(),
        StandardScalerND(dim=(0, 2, 3)),
        FNIRSClassifier(module=module, **params),
    )
