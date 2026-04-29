
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score
import os
import time
import logging
import numpy as np
import configparser
import torch
from typing import Tuple, Dict, Any, Union, List
import torch.nn as nn
from lifelines.utils import concordance_index
import matplotlib.pyplot as plt
from umap import UMAP


def get_surv_curve(surv: pd.DataFrame) -> plt.Axes:
    plot = surv.plot(drawstyle='steps-post')
    plot.set_ylabel('S(t | x)')
    plot.set_xlabel('Time')

    return plot


class HelperUMAP:
    def __init__(self, X: np.ndarray, **kwargs: Any):
        self.umap_obj = UMAP(**kwargs)
        self.embs = self.umap_obj.fit_transform(X)

    def __call__(self, labels: np.ndarray) -> plt.Figure:
        fig = plt.figure()
        ax = fig.add_subplot()
        points = ax.scatter(self.embs[:, 0], self.embs[:, 1], c=np.log(labels), s=20, cmap="Spectral")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.colorbar(points)

        return fig


def mtlr_survival(logits: torch.Tensor) -> torch.Tensor:
    G = torch.tril(torch.ones(logits.size(1),
                              logits.size(1))).to(logits.device)
    density = torch.softmax(logits, dim=1)
    return torch.matmul(density, G)


def compute_metric_at_times(metric: Any, time_true: np.ndarray, prob_pred: np.ndarray, event_observed: np.ndarray,
                            score_times: np.ndarray) -> List[float]:
    scores = []
    for time, pred in zip(score_times, prob_pred.T):
        target = time_true > time
        uncensored = target | event_observed.astype(bool)
        scores.append(metric(target[uncensored], pred[uncensored]))

    return scores


def brier_score_at_times(time_true: np.ndarray, prob_pred: np.ndarray, event_observed: np.ndarray, score_times: np.ndarray) -> List[float]:
    scores = compute_metric_at_times(brier_score_loss,
                                     time_true,
                                     prob_pred,
                                     event_observed,
                                     score_times)
    return scores


def roc_auc_at_times(time_true: np.ndarray, prob_pred: np.ndarray, event_observed: np.ndarray, score_times: np.ndarray) -> List[float]:
    scores = compute_metric_at_times(roc_auc_score,
                                     time_true,
                                     prob_pred,
                                     event_observed,
                                     score_times)
    return scores


def mtlr_hazard(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=1)[:, :-1] / (mtlr_survival(logits) + 1e-15)[:, 1:]


def mtlr_risk(logits: torch.Tensor) -> torch.Tensor:
    hazard = mtlr_hazard(logits)
    return torch.sum(hazard.cumsum(1), dim=1)


class AverageMeter(object):
    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val: float, n: int = 1) -> None:
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def reset_parameters(model: nn.Module) -> nn.Module:
    """Resets the parameters of a PyTorch module and its children."""
    for m in model.modules():
        try:
            m.reset_parameters()
        except AttributeError:
            continue
    return model

def read_config(ini_file):
    ''' Performs read config file and parses it.

    :param ini_file: (String) the path of a .ini file.
    :return config: (dict) the dictionary of information in ini_file.
    '''
    def _build_dict(items):
        return {item[0]: eval(item[1]) for item in items}
    # create configparser object
    cf = configparser.ConfigParser()
    # read .ini file
    cf.read(ini_file)
    config = {sec: _build_dict(cf.items(sec)) for sec in cf.sections()}
    return config

def c_index(risk_pred, y, e):
    ''' Performs calculating c-index

    :param risk_pred: (np.ndarray or torch.Tensor) model prediction
    :param y: (np.ndarray or torch.Tensor) the times of event e
    :param e: (np.ndarray or torch.Tensor) flag that records whether the event occurs
    :return c_index: the c_index is calculated by (risk_pred, y, e)
    '''
    if not isinstance(y, np.ndarray):
        y = y.detach().cpu().numpy()
    if not isinstance(risk_pred, np.ndarray):
        risk_pred = risk_pred.detach().cpu().numpy()
    if not isinstance(e, np.ndarray):
        e = e.detach().cpu().numpy()
    return concordance_index(y, risk_pred, e)

def adjust_learning_rate(optimizer, epoch, lr, lr_decay_rate):
    ''' Adjusts learning rate according to (epoch, lr and lr_decay_rate)

    :param optimizer: (torch.optim object)
    :param epoch: (int)
    :param lr: (float) the initial learning rate
    :param lr_decay_rate: (float) learning rate decay rate
    :return lr_: (float) updated learning rate
    '''
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr / (1+epoch*lr_decay_rate)
    return optimizer.param_groups[0]['lr']

def create_logger(logs_dir):
    ''' Performs creating logger

    :param logs_dir: (String) the path of logs
    :return logger: (logging object)
    '''
    # logs settings
    log_file = os.path.join(logs_dir,
                            time.strftime('%Y-%m-%d-%H-%M-%S', time.localtime(time.time())) + '.log')

    # initialize logger
    logger = logging.getLogger(__name__)
    logger.setLevel(level=logging.INFO)

    # initialize handler
    handler = logging.FileHandler(log_file)
    handler.setLevel(logging.INFO)
    handler.setFormatter(
        logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))

    # initialize console
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)

    # builds logger
    logger.addHandler(handler)
    logger.addHandler(console)

    return logger