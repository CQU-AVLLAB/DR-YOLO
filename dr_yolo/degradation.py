"""Geometry-preserving, nested synthetic weather trajectories.

These are training perturbations, not calibrated physical weather simulators.
Random fields, airlight and trajectory type are shared across all severity views.
"""
import torch
import torch.nn.functional as F


@torch.no_grad()
def weather_views(image, severities, kind=None):
    if kind is None:
        kind = ('haze', 'rain', 'lowlight')[int(torch.randint(3, ()).item())]
    noise = torch.randn_like(image)
    b, _, h, w = image.shape
    field = F.interpolate(torch.rand(b, 1, 8, 8, device=image.device), (h, w), mode='bilinear', align_corners=False)
    airlight = 0.75 + 0.2 * torch.rand(b, 3, 1, 1, device=image.device)
    if kind == 'rain':
        drops = (torch.rand(b, 1, h, w, device=image.device) > 0.995).float()
        streaks = F.max_pool2d(drops, kernel_size=(13, 3), stride=1, padding=(6, 1))
    views = [image]
    for severity in severities[1:]:
        s = float(severity)
        if kind == 'haze':
            opacity = s * (0.45 + 0.4 * field)
            degraded = image * (1 - opacity) + airlight * opacity
        elif kind == 'rain':
            degraded = image * (1 - 0.25 * s) + 0.12 * s + streaks * 0.65 * s
        elif kind == 'lowlight':
            degraded = image.clamp_min(1e-6).pow(1 + 1.5 * s) * (1 - 0.45 * s) + noise * 0.025 * s
        else:
            raise ValueError(kind)
        views.append(degraded.clamp(0, 1))
    return views, kind
