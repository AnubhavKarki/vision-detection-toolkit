"""Tests for score extraction and top-k filtering."""

import torch

from postprocessing.score_filtering import (
    logits_to_scores_sigmoid,
    sigmoid_topk_scores,
    softmax_topk_scores,
)


def test_sigmoid_topk_scores_shape():
    logits = torch.tensor([[[5.0, 0.1], [0.2, 4.5], [0.1, 0.1]]], dtype=torch.float32)
    top_scores, top_indices = sigmoid_topk_scores(logits, k=2)
    assert top_scores.shape == (1, 2)
    assert top_indices.shape == (1, 2)


def test_sigmoid_topk_scores_values():
    logits = torch.tensor([[[10.0, -10.0], [-10.0, 10.0]]], dtype=torch.float32)
    top_scores, top_indices = sigmoid_topk_scores(logits, k=2)
    assert top_scores[0, 0] > 0.9
    assert top_scores[0, 1] > 0.9


def test_logits_to_scores_sigmoid_flatten():
    logits = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    scores = logits_to_scores_sigmoid(logits)
    assert scores.shape == (1, 4)


def test_softmax_topk_scores_excludes_last_class():
    logits = torch.randn(1, 3, 4)
    top_scores, top_indices = softmax_topk_scores(logits, k=3)
    assert top_scores.shape == (1, 3)
    num_classes = 3
    flat_size = 3 * num_classes
    assert top_indices.max().item() < flat_size
