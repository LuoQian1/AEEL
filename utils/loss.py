from numpy.core.numeric import cross
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np


def regression_loss(x, y):
    # x, y are in shape (N, C)
    x = F.normalize(x, dim=1)
    y = F.normalize(y, dim=1)
    return 2 - 2 * (x * y).sum(dim=-1)


def entropy(p):
    return Categorical(probs=p).entropy()


def conf_penalty(outputs):
    outputs = outputs.clamp(min=1e-12)
    probs = torch.softmax(outputs, dim=1)
    return torch.mean(torch.sum(probs.log() * probs, dim=1))


def entropy_loss(logits, reduction='mean'):

    losses = entropy(F.softmax(logits, dim=1))  # (N)
    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def cross_entropy(logits, labels, reduction='mean'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'

    log_logits = F.log_softmax(logits, dim=1)
    losses = -torch.sum(log_logits * labels, dim=1)  # (N)

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def reversed_cross_entropy(logits, labels, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    pred = F.softmax(logits, dim=1)
    pred = torch.clamp(pred, min=1e-7, max=1.0)
    labels = torch.clamp(labels, min=1e-4, max=1.0)
    losses = -torch.sum(pred * torch.log(labels), dim=1)

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def normalized_cross_entropy(logits, labels, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    log_logits = F.log_softmax(logits, dim=1)
    losses = - torch.sum(labels * log_logits, dim=1) / ( - torch.bmm(labels.unsqueeze(dim=2), log_logits.unsqueeze(dim=1)).sum(dim=(1,2)))

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def symmetric_cross_entropy(logits, labels, alpha, beta, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    ce = cross_entropy(logits, labels, reduction=reduction)
    rce = reversed_cross_entropy(logits, labels, reduction=reduction)
    return alpha * ce + beta * rce


def generalized_cross_entropy(logits, labels, rho=0.7, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    pred = F.softmax(logits, dim=1)
    pred = torch.clamp(pred, min=1e-7, max=1.0)
    losses = torch.sum(labels * ((1.0 - torch.pow(pred, rho)) / rho), dim=1)

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def normalized_generalized_cross_entropy(logits, labels, rho=0.7, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    pred = F.softmax(logits, dim=1)
    pred = torch.clamp(pred, min=1e-7, max=1.0)
    pred_pow = torch.pow(pred, rho)
    losses = (1 - torch.sum(labels * pred_pow, dim=1)) / (C - torch.bmm(labels.unsqueeze(dim=2), pred_pow.unsqueeze(dim=1)).sum(dim=(1,2)))

    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / logits.size(0)
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def mae_loss(logits, labels, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    pred = logits.softmax(dim=1)
    losses = torch.abs(pred - labels).sum(dim=1)
    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / N
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def mse_loss(logits, labels, reduction='none'):
    """
    :param logits: shape: (N, C)
    :param labels: shape: (N, C)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    N, C = logits.shape
    assert labels.size(0) == N and labels.size(1) == C, f'label tensor shape is {labels.shape}, while logits tensor shape is {logits.shape}'
    pred = logits.softmax(dim=1)
    losses = torch.sum((pred - labels)**2, dim=1)
    if reduction == 'none':
        return losses
    elif reduction == 'mean':
        return torch.sum(losses) / N
    elif reduction == 'sum':
        return torch.sum(losses)
    else:
        raise AssertionError('reduction has to be none, mean or sum')


def active_passive_loss(logits, labels, alpha=10.0, beta=1.0, active='nce', passive='mae', rho = 0.7, reduction='none'):
    """
    ICML 2020 - Normalized Loss Functions for Deep Learning with Noisy Labels
    https://github.com/HanxunH/Active-Passive-Losses/blob/master/loss.py
    
    a loss is deﬁned “Active” if it only optimizes at q(k=y|x)=1, otherwise, a loss is deﬁned as “Passive”

    :param logits: shape: (N, C)
    :param labels: shape: (N)
    :param reduction: options: "none", "mean", "sum"
    :return: loss or losses
    """
    if active == 'ce':
        active_loss = cross_entropy(logits, labels, reduction=reduction)
    elif active == 'nce':
        active_loss = normalized_cross_entropy(logits, labels, reduction=reduction)
    elif active == 'gce':
        active_loss = generalized_cross_entropy(logits, labels, rho=rho, reduction=reduction)
    elif active == 'ngce':
        active_loss = normalized_generalized_cross_entropy(logits, labels, rho=rho, reduction=reduction)
    else:
        raise AssertionError(f'active loss: {active} is not supported yet')

    if passive == 'mae':
        passive_loss = mae_loss(logits, labels, reduction=reduction)
    elif passive == 'mse':
        passive_loss = mse_loss(logits, labels, reduction=reduction)
    elif passive == 'rce':
        passive_loss = reversed_cross_entropy(logits, labels, reduction=reduction)
    else:
        raise AssertionError(f'passive loss: {passive} is not supported yet')

    return  alpha * active_loss + beta * passive_loss
    

def label_smoothing_cross_entropy(logits, labels, epsilon=0.1, reduction='none'):
    N = logits.size(0)
    C = logits.size(1)
    smoothed_label = torch.full(size=(N, C), fill_value=epsilon / (C - 1))
    smoothed_label.scatter_(dim=1, index=torch.unsqueeze(labels, dim=1).cpu(), value=1 - epsilon)
    if logits.is_cuda:
        smoothed_label = smoothed_label.cuda()
    return cross_entropy(logits, smoothed_label, reduction)


class SmoothingLabelCrossEntropyLoss(nn.Module):
    def __init__(self, epsilon=0.1, reduction='mean'):
        super().__init__()
        self._epsilon = epsilon
        self._reduction = reduction

    def forward(self, logits, labels):
        return label_smoothing_cross_entropy(logits, labels, self._epsilon, self._reduction)


class ScatteredCrossEntropyLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self._reduction = reduction

    def forward(self, logits, labels):
        return cross_entropy(logits, labels, self._reduction)


class SemiLoss(nn.Module):
    def __init__(self):
        super(SemiLoss, self).__init__()

    def forward(self, logits_x, targets_x, logits_u, targets_u):
        probs_u = torch.softmax(logits_u, dim=1)
        Lx = -torch.mean(torch.sum(F.log_softmax(logits_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((probs_u - targets_u)**2)
        return Lx, Lu
    

class NegEntropyLoss(nn.Module):
    def __init__(self):
        super(NegEntropyLoss, self).__init__()

    def forward(self, logits):
        probs = torch.softmax(logits, dim=1)
        return torch.mean(torch.sum(probs * torch.log(probs), dim=1))


class SoftEntropyLoss(nn.Module):
    def __init__(self):
        super(SoftEntropyLoss, self).__init__()
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, logits, targets):
        log_probs = self.log_softmax(logits)
        return (- F.softmax(targets, dim=1).detach() * log_probs).mean(1)


class OVAAllLoss(nn.Module):
    """
    The negative classes are the classes except the target class.
    """
    def __init__(self):
        super(OVAAllLoss, self).__init__()
    
    def forward(self, logits_open, targets):
        logits_open = logits_open.view(logits_open.size(0), 2, -1)
        logits_open = F.softmax(logits_open, 1)
        label_s_sp = torch.zeros((logits_open.size(0), logits_open.size(2))).long().to(targets.device)
        label_range = torch.arange(0, logits_open.size(0)).long()
        label_s_sp[label_range, targets] = 1
        # use all negative classes comput neg loss, which are all the classes except the target class
        label_sp_neg = 1 - label_s_sp
        open_loss = torch.mean(torch.sum(-torch.log(logits_open[:, 1, :] + 1e-8) * label_s_sp, 1))
        open_loss_neg = torch.mean(torch.sum(-torch.log(logits_open[:, 0, :] + 1e-8) * label_sp_neg, 1))
        Lo = open_loss_neg + open_loss
        return Lo


class SoftOVAOODLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super(SoftOVAOODLoss, self).__init__()
        self.reduction = reduction

    def forward(self, logits_open, targets_soft, unk_idx=None):
        """Soft OVA Out-of-Distribution Loss, the negative loss is the rest of the classes except the target class.

        Args:
            logits_open (tensor): OVA output with size [bsz, 2, n_classes]
            targets_soft (tensor): soft labels with size [bsz, n_classes]
            unk_idx (tensor_bool): index for unknown class [bsz]

        Returns:
            tensor : mean loss value
        """
        logits_open = logits_open.view(logits_open.size(0), 2, -1)
        logits_open = F.softmax(logits_open, 1)
        label_s_sp = torch.clone(targets_soft)
        if unk_idx is not None:
            label_s_sp[unk_idx, :] = 0
        label_sp_neg = 1 - label_s_sp
        if self.reduction == 'none':
            open_loss = torch.sum(-torch.log(logits_open[:, 1, :] + 1e-8) * label_s_sp, 1)
            open_loss_neg = torch.sum(-torch.log(logits_open[:, 0, :] + 1e-8) * label_sp_neg, 1)  # all
        else:
            open_loss = torch.mean(torch.sum(-torch.log(logits_open[:, 1, :] + 1e-8) * label_s_sp, 1))
            open_loss_neg = torch.mean(torch.sum(-torch.log(logits_open[:, 0, :] + 1e-8) * label_sp_neg, 1))  # all
        Lo = open_loss_neg + open_loss
        return Lo


def mb_sup_loss(logits_mb, labels):
    """多二元分类器监督损失"""
    batch_size = logits_mb.size(0)
    logits_mb = logits_mb.view(batch_size, 2, -1)
    num_classes = logits_mb.size(2)

    probs_mb = F.softmax(logits_mb, 1)

    # 创建目标标签
    label_s_sp = torch.zeros((batch_size, num_classes)).long().to(labels.device)
    label_range = torch.arange(0, batch_size).long().to(labels.device)
    label_s_sp[label_range, labels] = 1
    label_sp_neg = 1 - label_s_sp

    # 计算损失
    open_loss = torch.mean(torch.sum(-torch.log(probs_mb[:, 1, :] + 1e-8) * label_s_sp, 1))
    open_loss_neg = torch.mean(torch.max(-torch.log(probs_mb[:, 0, :] + 1e-8) * label_sp_neg, 1)[0])

    return open_loss_neg + open_loss


class IOMatchLoss(nn.Module):
    """IOMatch总损失函数"""

    def __init__(self, lambda_u=1.0, lambda_mb=1.0, lambda_op=1.0, p_cutoff=0.95, q_cutoff=0.5):
        super(IOMatchLoss, self).__init__()
        self.lambda_u = lambda_u
        self.lambda_mb = lambda_mb
        self.lambda_op = lambda_op
        self.p_cutoff = p_cutoff
        self.q_cutoff = q_cutoff

    def forward(self, outputs_lb, outputs_ulb_w, outputs_ulb_s, y_lb):
        # 监督损失
        sup_closed_loss = F.cross_entropy(outputs_lb['logits'], y_lb)
        sup_mb_loss = mb_sup_loss(outputs_lb['logits_mb'], y_lb)
        sup_loss = sup_closed_loss + self.lambda_mb * sup_mb_loss

        # 生成开放集目标
        with torch.no_grad():
            # 闭集预测
            p = F.softmax(outputs_ulb_w['logits'], dim=-1)

            # 多二元分类器预测
            logits_mb = outputs_ulb_w['logits_mb'].view(outputs_ulb_w['logits_mb'].size(0), 2, -1)
            r = F.softmax(logits_mb, 1)

            # 计算开放集目标
            tmp_range = torch.arange(0, p.size(0)).long().to(p.device)
            o_neg = r[tmp_range, 0, :]
            o_pos = r[tmp_range, 1, :]

            q = torch.zeros((p.size(0), p.size(1) + 1)).to(p.device)
            q[:, :p.size(1)] = p * o_pos
            q[:, p.size(1)] = torch.sum(p * o_neg, 1)

            # 计算内点掩码
            out_scores = torch.sum(p * r[tmp_range, 0, :], 1)
            in_mask = (out_scores < 0.5)

            # 过滤掩码
            p_mask = (p.max(1)[0] > self.p_cutoff).float()
            q_mask = (q.max(1)[0] > self.q_cutoff).float()

        # 闭集一致性损失
        ui_loss = F.mse_loss(
            F.softmax(outputs_ulb_s['logits'], dim=1),
            p
        ) * (in_mask.float() * p_mask)

        # 开放集一致性损失
        op_loss = F.mse_loss(
            F.softmax(outputs_ulb_s['logits_open'], dim=1),
            q
        ) * q_mask

        # 总损失
        total_loss = sup_loss + self.lambda_u * ui_loss.mean() + self.lambda_op * op_loss.mean()

        return total_loss, {
            'sup_closed_loss': sup_closed_loss.item(),
            'sup_mb_loss': sup_mb_loss.item(),
            'ui_loss': ui_loss.mean().item(),
            'op_loss': op_loss.mean().item(),
            'in_mask_ratio': in_mask.float().mean().item(),
            'p_mask_ratio': p_mask.mean().item(),
            'q_mask_ratio': q_mask.mean().item()
        }