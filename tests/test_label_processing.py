"""Tests for label and box index derivation from flattened indices."""

import torch

from postprocessing.label_processing import (
    box_indices_from_flat_indices,
    labels_from_flat_indices,
)


def test_labels_from_flat_indices():
    num_classes = 7
    flat_indices = torch.tensor([0, 7, 14, 3, 10])
    labels = labels_from_flat_indices(flat_indices, num_classes)
    expected = torch.tensor([0, 0, 0, 3, 3])
    assert torch.equal(labels, expected)


def test_box_indices_from_flat_indices():
    num_classes = 7
    flat_indices = torch.tensor([0, 7, 14, 3, 10])
    box_indices = box_indices_from_flat_indices(flat_indices, num_classes)
    expected = torch.tensor([0, 1, 2, 0, 1])
    assert torch.equal(box_indices, expected)


def test_roundtrip_flat_index():
    num_classes = 5
    query_idx = 2
    class_idx = 3
    flat_idx = query_idx * num_classes + class_idx
    assert labels_from_flat_indices(torch.tensor([flat_idx]), num_classes).item() == class_idx
    assert box_indices_from_flat_indices(torch.tensor([flat_idx]), num_classes).item() == query_idx
