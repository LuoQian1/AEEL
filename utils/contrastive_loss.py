# This loss is adopted from https://github.com/TencentYoutuResearch/Classification-SemiCLS/blob/main/loss/soft_supconloss.py
""" The Code is under Tencent Youtu Public Rule
Part of the code is adopted form SupContrast as in the comment in the class
"""
from __future__ import print_function
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftSupMixupConLossWithBoundary(nn.Module):
    """
    Supervised Contrastive Learning with Mixup support, enhanced with Boundary Learning.
    OOD features, when provided, are treated as strong negative samples for all ID anchors.
    """

    def __init__(self, temperature=0.07, contrast_mode='all', base_temperature=0.07):
        super(SoftSupMixupConLossWithBoundary, self).__init__()
        self.temperature = temperature
        self.contrast_mode = contrast_mode
        self.base_temperature = base_temperature


    def forward(self, features, max_probs, labels=None,
                mix_index_weak=None, mix_index_strong=None,
                lam1=None, lam2=None,
                select_vec=None,
                features_ood=None,  # NEW: Accept optional OOD features
                **kwargs):  # Added **kwargs to handle unused parameters gracefully
        """
        Args:
            features: hidden vector of shape [bsz, n_views, ...].
            max_probs: weights for samples.
            labels: ground truth of shape [bsz].
            mix_index_weak/strong, lam1/lam2: parameters for mixup.
            select_vec: vector indicating if a sample is ID (1) or to be ignored (0).
            features_ood: OOD hidden vectors of shape [ood_bsz, n_views, ...].
        """
        device = features.device

        if len(features.shape) < 3:
            raise ValueError('`features` needs to be [bsz, n_views, ...]')

        batch_size = features.shape[0]

        # This part handles mask creation based on labels, weights, and mixup.
        # It's complex but we will leave it as is, as it correctly computes the masks for ID samples.
        if labels is not None:
            labels_major = labels
            labels_minor_w = labels[mix_index_weak]
            labels_minor_s = labels[mix_index_strong]
            labels_major = labels_major.contiguous().view(-1, 1)
            labels_minor_w = labels_minor_w.contiguous().view(-1, 1)
            labels_minor_s = labels_minor_s.contiguous().view(-1, 1)
            mask_major = torch.eq(labels_major, labels_major.T).float()
            mask_minor_w = torch.eq(labels_minor_w, labels_major.T).float()
            mask_minor_s = torch.eq(labels_minor_s, labels_major.T).float()

            max_probs_major = max_probs
            max_probs_minor_w = max_probs[mix_index_weak]
            max_probs_minor_s = max_probs[mix_index_strong]
            max_probs_major = max_probs_major.contiguous().view(-1, 1)
            max_probs_minor_w = max_probs_minor_w.contiguous().view(-1, 1)
            max_probs_minor_s = max_probs_minor_s.contiguous().view(-1, 1)
            score_mask_major = torch.matmul(max_probs_major, max_probs_major.T)
            score_mask_minor_w = torch.matmul(max_probs_minor_w, max_probs_major.T)
            score_mask_minor_s = torch.matmul(max_probs_minor_s, max_probs_major.T)

            score_mask_major.fill_diagonal_(1)
            score_mask_minor_w.fill_diagonal_(1)
            score_mask_minor_s.fill_diagonal_(1)

            mask_major = mask_major.mul(score_mask_major)
            mask_minor_w = mask_minor_w.mul(score_mask_minor_w)
            mask_minor_s = mask_minor_s.mul(score_mask_minor_s)

            if select_vec is not None:
                def build_sel_mat(select_vec_input_left, select_vec_input_right):
                    select_mask = torch.clone(select_vec_input_left).float()
                    select_mask[select_vec_input_left == 0] = -1
                    select_elements = torch.eq(select_mask.reshape([-1, 1]),
                                               select_vec_input_right.reshape([-1, 1]).T).float()
                    select_elements += torch.eye(select_vec_input_left.shape[0], device=device)
                    select_elements[select_elements > 1] = 1
                    return torch.ones_like(select_vec_input_left, device=device) * select_elements

                select_mat_major = build_sel_mat(select_vec, select_vec)
                select_mat_minor_w = build_sel_mat(select_vec[mix_index_weak], select_vec)
                select_mat_minor_s = build_sel_mat(select_vec[mix_index_strong], select_vec)

                mask_major = mask_major.mul(select_mat_major)
                mask_minor_w = mask_minor_w.mul(select_mat_minor_w)
                mask_minor_s = mask_minor_s.mul(select_mat_minor_s)

            mask_sup_major = mask_major.repeat(2, 2)
            mask_sup_minor = torch.cat([mask_minor_w.repeat(1, 2), mask_minor_s.repeat(1, 2)], dim=0)

            labels_unsup = torch.arange(batch_size, device=device).long().unsqueeze(1)
            mask_unsup_minor_w = torch.eq(labels_unsup[mix_index_weak], labels_unsup.T).float()
            mask_unsup_minor_s = torch.eq(labels_unsup[mix_index_strong], labels_unsup.T).float()
            mask_unsup_minor = torch.cat([mask_unsup_minor_w.repeat(1, 2), mask_unsup_minor_s.repeat(1, 2)], dim=0)
            mask_unsup_major = torch.eye(batch_size, device=device).repeat(2, 2)
        else:
            raise ValueError("Labels cannot be None for this modified loss.")

        # [bsz * n_views, dim]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)
        anchor_feature = contrast_feature
        anchor_count = 2

        # ================================= NEW: INJECT OOD FEATURES =================================
        # This is the core modification.
        # We check if OOD features are provided. This handles the warmup phase correctly.

        has_ood = features_ood is not None and features_ood.shape[0] > 0

        if has_ood:
            # Unbind the 2 views (weak, strong) of OOD features and concatenate them
            ood_contrast_feature = torch.cat(torch.unbind(features_ood, dim=1), dim=0)
            # Combine ID and OOD features to form the full set of keys for contrastive loss
            full_contrast_feature = torch.cat([contrast_feature, ood_contrast_feature], dim=0)
        else:
            # If no OOD features, proceed as normal
            full_contrast_feature = contrast_feature
        # =========================================================================================

        # Compute logits (similarity matrix)
        # anchor_feature is only ID samples, full_contrast_feature contains ID + OOD
        anchor_dot_contrast = torch.div(
            torch.matmul(anchor_feature, full_contrast_feature.T),
            self.temperature)

        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # The supervised masks (mask_sup_major, etc.) are only for ID-vs-ID comparisons.
        # When we add OOD samples, these OOD samples should NEVER be positives.
        # We need to pad the existing masks to match the new similarity matrix dimension.
        if has_ood:
            ood_bsz = ood_contrast_feature.shape[0]  # This will be ood_loader_batch_size * 2
            # Pad the masks with zeros on the right, as OOD samples are never positive pairs for ID anchors.
            mask_sup_major = nn.functional.pad(mask_sup_major, (0, ood_bsz), "constant", 0)
            mask_sup_minor = nn.functional.pad(mask_sup_minor, (0, ood_bsz), "constant", 0)
            mask_unsup_major = nn.functional.pad(mask_unsup_major, (0, ood_bsz), "constant", 0)
            mask_unsup_minor = nn.functional.pad(mask_unsup_minor, (0, ood_bsz), "constant", 0)

        # Mask-out self-contrast cases
        logits_mask = torch.ones_like(logits, device=device)
        # The original self-contrast mask is only for the ID part
        id_logits_mask_part = torch.scatter(
            torch.ones_like(mask_sup_major[:, :2 * batch_size]),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(device),
            0
        )
        # Update the full logits_mask
        logits_mask[:, :2 * batch_size] = id_logits_mask_part

        mask_sup_major = mask_sup_major * logits_mask
        mask_sup_minor = mask_sup_minor * logits_mask
        mask_unsup_major = mask_unsup_major * logits_mask
        mask_unsup_minor = mask_unsup_minor * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True) + 1e-9)

        # The rest of the loss calculation logic remains the same, as it operates on the log_prob
        # and the already-padded masks.
        mean_log_prob_pos_sup_major = (mask_sup_major * log_prob).sum(1) / (
                    mask_sup_major.sum(1) + mask_unsup_major.sum(1) + 1e-9)
        mean_log_prob_pos_unsup_major = (mask_unsup_major * log_prob).sum(1) / (
                    mask_sup_major.sum(1) + mask_unsup_major.sum(1) + 1e-9)
        mean_log_prob_pos_sup_minor = (mask_sup_minor * log_prob).sum(1) / (
                    mask_sup_minor.sum(1) + mask_unsup_minor.sum(1) + 1e-9)
        mean_log_prob_pos_unsup_minor = (mask_unsup_minor * log_prob).sum(1) / (
                    mask_sup_minor.sum(1) + mask_unsup_minor.sum(1) + 1e-9)

        loss1a = -lam1 * mean_log_prob_pos_unsup_major[
            :int(len(mean_log_prob_pos_unsup_major) / 2)] - lam1 * mean_log_prob_pos_sup_major[
                     :int(len(mean_log_prob_pos_sup_major) / 2)]
        loss1b = -lam2 * mean_log_prob_pos_unsup_major[
            int(len(mean_log_prob_pos_unsup_major) / 2):] - lam2 * mean_log_prob_pos_sup_major[
                     int(len(mean_log_prob_pos_sup_major) / 2):]
        loss1 = torch.cat((loss1a, loss1b))

        loss2a = -(1.0 - lam1) * mean_log_prob_pos_unsup_minor[:int(len(mean_log_prob_pos_unsup_minor) / 2)] - (
                    1.0 - lam1) * mean_log_prob_pos_sup_minor[:int(len(mean_log_prob_pos_sup_minor) / 2)]
        loss2b = -(1.0 - lam2) * mean_log_prob_pos_unsup_minor[int(len(mean_log_prob_pos_unsup_minor) / 2):] - (
                    1.0 - lam2) * mean_log_prob_pos_sup_minor[int(len(mean_log_prob_pos_sup_minor) / 2):]
        loss2 = torch.cat((loss2a, loss2b))

        loss = loss1 + loss2
        loss = loss.view(2, batch_size).mean()

        return loss
