import torch
from visual_latent16.models import VisualMemory

def split_input(target, first, copied, original, generator):
    difference = original * .05 * torch.empty_like(original).uniform_(-1., 1., generator=generator)
    target[:, first:first + original.shape[1]].copy_(.5 * original + difference)
    target[:, copied:copied + original.shape[1]].copy_(.5 * original - difference)


@torch.no_grad()
def widen(vision):
    precision = {"fine": "fine_wide", "fine_wide": "fine_wider"}.get(vision.precision)
    if (precision is None or vision.orientation_readout is not None
            or vision.spatial_context is not None or vision.grasp_heading is not None):
        raise ValueError("Expected the original fine RGB encoder with its optional spatial grid")
    device = next(vision.parameters()).device
    assert device.type == "cpu"
    with torch.random.fork_rng(devices=[]):
        wider = VisualMemory(precision=precision, view_count=vision.view_count, dim=vision.memory.hidden_size,
                             spatial_grid_size=vision.spatial_grid_size)
    generator = torch.Generator(device="cpu").manual_seed(20261212)
    for layer in range(0, len(vision.cnn), 3):
        conv, norm = vision.cnn[layer:layer + 2]
        larger, large_norm = wider.cnn[layer:layer + 2]
        if layer == 0:
            larger.weight.copy_(conv.weight.repeat(2, 1, 1, 1))
        else:
            channels = conv.in_channels
            repeated = conv.weight.repeat(2, 1, 1, 1)
            split_input(larger.weight, 0, channels, repeated, generator)
        larger.bias.copy_(conv.bias.repeat(2))
        large_norm.weight.copy_(norm.weight.repeat(2))
        large_norm.bias.copy_(norm.bias.repeat(2))

    projection = vision.projection[0]
    large_projection = wider.projection[0]
    channels = vision.cnn[-3].out_channels
    for view in range(vision.view_count):
        start = view * channels * 3
        large_start = view * channels * 6
        xy = projection.weight[:, start:start + 2 * channels]
        average = projection.weight[:, start + 2 * channels:start + 3 * channels]
        split_input(large_projection.weight, large_start, large_start + 2 * channels, xy, generator)
        split_input(large_projection.weight, large_start + 4 * channels, large_start + 5 * channels, average, generator)
        if vision.spatial_grid_size:
            grid_columns = channels * vision.spatial_grid_size**2
            start = view * grid_columns
            grid = vision.spatial_projection.weight[:, start:start + grid_columns]
            large_start = view * 2 * grid_columns
            split_input(wider.spatial_projection.weight, large_start, large_start + grid_columns, grid, generator)
    large_projection.bias.copy_(projection.bias)
    wider.projection[1].load_state_dict(vision.projection[1].state_dict())
    wider.memory.load_state_dict(vision.memory.state_dict())
    wider.norm.load_state_dict(vision.norm.state_dict())
    return wider
