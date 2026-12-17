"""Device selection and neural X-ray projection shared by the demo entry points."""
import math
import time

import numpy as np
import torch

from src.render import render


def inference_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_info(device):
    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return dict(device=name, device_type=device.type, torch=torch.__version__, cuda=torch.version.cuda)


@torch.no_grad()
def project(model, fine, render_options, geo, display_rotation, azimuth, elevation, resolution, progress=None):
    """Trace the browser camera's rays in native scanner coordinates."""
    device = next(model.parameters()).device
    theta, phi = math.radians(azimuth), math.radians(elevation)
    inverse = np.asarray(display_rotation).T
    eye_world = np.array([math.cos(phi) * math.cos(theta), math.sin(phi), -math.cos(phi) * math.sin(theta)])
    right_world = np.array([-math.sin(theta), 0., -math.cos(theta)])
    up_world = np.cross(right_world, -eye_world)
    eye_direction, right, up = (inverse @ value for value in (eye_world, right_world, up_world))
    forward = -eye_direction
    rows, columns = torch.meshgrid(torch.arange(resolution, device=device),
                                    torch.arange(resolution, device=device), indexing="ij")
    u = (columns + .5 - resolution / 2) * float(geo.sDetector[0]) / resolution
    v = (resolution / 2 - rows - .5) * float(geo.sDetector[1]) / resolution
    direction = (torch.tensor(forward, dtype=torch.float32, device=device)
                 + (u / geo.DSD)[..., None] * torch.tensor(right, dtype=torch.float32, device=device)
                 + (v / geo.DSD)[..., None] * torch.tensor(up, dtype=torch.float32, device=device))
    direction = torch.nn.functional.normalize(direction.reshape(-1, 3), dim=-1)
    origins = torch.tensor(eye_direction * geo.DSO, dtype=torch.float32, device=device).expand_as(direction)
    half = torch.tensor(geo.sVoxel / 2, dtype=torch.float32, device=device)
    safe = torch.where(direction.abs() < 1e-8, torch.full_like(direction, 1e-8), direction)
    first, second = (-half - origins) / safe, (half - origins) / safe
    near = torch.minimum(first, second).max(dim=-1).values.clamp_min(0)
    far = torch.maximum(first, second).min(dim=-1).values
    hits = far > near
    rays = torch.cat((origins[hits], direction[hits], near[hits, None], far[hits, None]), dim=-1)
    result = torch.zeros(resolution * resolution, dtype=torch.float32, device=device)

    options = dict(render_options, perturb=False, raw_noise_std=0.)
    rays_per_batch = 1024 if device.type == "cuda" else 256
    total = len(rays)
    values = []
    if progress is not None:
        progress(0.0)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    for start in range(0, total, rays_per_batch):
        end = min(start + rays_per_batch, total)
        values.append(render(rays[start:end], model, fine, **options)["acc"])
        if progress is not None and end < total:
            progress(end / total)
    if values:
        result[hits] = torch.cat(values)
    # The copy waits for the final CUDA batch before reporting completion.
    image = result.reshape(resolution, resolution).cpu().numpy()
    compute_ms = (time.perf_counter() - started) * 1000
    if not np.isfinite(image).all():
        raise ValueError("The rendered X-ray projection contains nonfinite values")
    if progress is not None:
        progress(1.0)
    return image, compute_ms
