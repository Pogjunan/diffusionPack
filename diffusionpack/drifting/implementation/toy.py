import argparse
import json
from pathlib import Path
import time

import torch

from .backbone import MLP
from .loss import drifting_loss


def sample_real(count, device, random):
    parity = torch.randint(2, (count, 1), device=device, generator=random)
    cells = 2 * torch.randint(2, (count, 2), device=device, generator=random) + parity
    points = (cells + torch.rand(count, 2, device=device, generator=random) - 2) / 2
    return points + 0.05 * torch.randn(count, 2, device=device, generator=random)


def compare(real, generated, directions):
    cell = ((generated + 1) * 2).floor().long()
    inside = ((cell >= 0) & (cell < 4)).all(1)
    valid = inside & (cell[:, 0] % 2 == cell[:, 1] % 2)
    real_projection = (real @ directions.T).sort(dim=0).values
    gen_projection = (generated @ directions.T).sort(dim=0).values
    return {"sliced_wasserstein_1": float((real_projection - gen_projection).abs().mean()),
            "checkerboard_fraction": float(valid.float().mean()),
            "occupied_target_cells": int(torch.unique(4 * cell[valid, 0] + cell[valid, 1]).numel()),
            "rms": float(generated.square().mean().sqrt())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--noise-dim", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2 or not 0 < args.temperature < float("inf"):
        raise ValueError("Positive steps, at least two samples, and finite positive temperature are required")
    if args.device == "cpu":
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    model = MLP(args.noise_dim, args.hidden_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    random = torch.Generator(device=device).manual_seed(args.seed + 1)
    eval_random = torch.Generator(device=device).manual_seed(args.seed + 2)
    real = sample_real(4096, device, eval_random)
    noise = torch.randn(4096, args.noise_dim, device=device, generator=eval_random)
    angles = torch.arange(64, device=device) * torch.pi / 64
    directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
    history, snapshots = [], []
    started = time.perf_counter()
    for step in range(args.steps + 1):
        if step in (0, 100, 500, 1000, args.steps) or step % 500 == 0:
            with torch.no_grad():
                generated = model(noise)
                metrics = compare(real, generated, directions)
                history.append({"step": step, **metrics})
                snapshots.append((step, generated.cpu().numpy()))
                print(json.dumps(history[-1]), flush=True)
        if step == args.steps:
            break
        positive = sample_real(args.batch_size, device, random)
        generated = model(torch.randn(args.batch_size, args.noise_dim, device=device, generator=random))
        loss = drifting_loss(generated, positive, args.temperature)
        if not loss.isfinite():
            raise RuntimeError("Non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result = {"config": vars(args), "parameters": sum(p.numel() for p in model.parameters()),
              "torch_version": torch.__version__, "seconds": time.perf_counter() - started,
              "reference": compare(real, sample_real(len(real), device, eval_random), directions),
              "history": history}
    (output / "metrics.json").write_text(json.dumps(result, indent=2))
    torch.save({"model": model.state_dict(), "config": vars(args)}, output / "latest.pt")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(snapshots) + 1, figsize=(2.5 * (len(snapshots) + 1), 2.7))
    panels = [("Real", real.cpu().numpy())] + [(f"Step {step}", points) for step, points in snapshots]
    for ax, (title, points) in zip(axes, panels):
        ax.scatter(points[:, 0], points[:, 1], s=2, alpha=0.35)
        ax.set_title(title)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(output / "samples.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
