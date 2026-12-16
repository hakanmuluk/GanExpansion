"""Isolate the rendered skill overlay using its paired RGB observation."""

import torch


def marker_difference(unmarked, marked):
    if unmarked.shape != marked.shape or unmarked.dtype != torch.uint8 or marked.dtype != torch.uint8:
        raise ValueError("Marker contrast requires equal uint8 RGB frames")
    delta = marked.to(torch.int16) - unmarked.to(torch.int16)
    # A small tolerance suppresses repeat-render dithering. Neutral pixels
    # represent an unchanged observation; signed color changes remain visible.
    delta.masked_fill_(delta.abs() < 3, 0)
    return (128 + 2 * delta).clamp_(0, 255).to(torch.uint8)
