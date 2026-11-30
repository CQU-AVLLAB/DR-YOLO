"""Pure routing functions; all decisions are detached from autograd."""
import torch


def aligned_iou(a, b, eps=1e-7):
    """Pairwise-aligned xyxy IoU (not a full N by N matrix)."""
    inter = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp_min(0).prod(-1)
    area_a = (a[..., 2:] - a[..., :2]).clamp_min(0).prod(-1)
    area_b = (b[..., 2:] - b[..., :2]).clamp_min(0).prod(-1)
    return inter / (area_a + area_b - inter + eps)


@torch.no_grad()
def prefix_boundary(reliable):
    """[levels, objects] -> -1 invalid, 0/1 observed boundary, 2 right censored."""
    return reliable.to(torch.long).cumprod(0).sum(0) - 1


@torch.no_grad()
def route(boundary, student_level, config):
    k = int(student_level)
    last = len(config.severities) - 1
    reference = boundary.clamp(min=0, max=k - 1)
    if config.reference_mode == 'original':
        reference = torch.zeros_like(reference)
    valid = (boundary >= 0) & (k <= boundary + 1)
    if config.boundary_weighting:
        weight = torch.exp(-(k - boundary.float()).square() / (2 * config.boundary_sigma**2))
        weight = torch.where(boundary == last, torch.full_like(weight, config.censored_weight), weight)
    else:
        weight = torch.ones_like(boundary, dtype=torch.float)
    return reference, weight * valid, valid
