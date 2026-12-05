"""D adapter checks; synthetic tensors verify code, not SSI forecast accuracy."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from diffusionpack import diffusion
from diffusionpack.backbone.prediction_unet import PredictionUNet
from diffusionpack.main import train
from diffusionpack.main.inference_prediction import infer_prediction
from diffusionpack.main.train_prediction import train_prediction
from diffusionpack.prediction import prediction_epsilon, prediction_loss, prediction_sample
from diffusionpack.prediction_config import PredictionInferenceConfig, PredictionTrainConfig
from diffusionpack.restore import restore_loss, restore_sample


class FixedOutput:
    def __init__(self, output, parameterization="v"):
        self.output = output
        self.output_parameterization = parameterization
        self.target_channels = output.shape[1]

    def __call__(self, noisy, gamma, history):
        return self.output


@pytest.mark.parametrize("channels", [1, 4, 6])
def test_v_to_epsilon_uses_matching_noise_level(channels):
    generator = torch.Generator().manual_seed(81)
    gamma = torch.tensor([0.9999, 0.5, 4.03583e-5])
    a = gamma.sqrt()[:, None, None, None]
    s = (1 - gamma).sqrt()[:, None, None, None]
    future = torch.randn((3, channels, 4, 4), generator=generator)
    noise = torch.randn(future.shape, generator=generator)
    history = torch.randn((3, 5, 4, 4), generator=generator)
    noisy = a * future + s * noise
    raw_v = a * noise - s * future
    actual = prediction_epsilon(FixedOutput(raw_v), noisy, gamma, history)
    torch.testing.assert_close(actual, noise, atol=5e-7, rtol=2e-6)


def test_epsilon_objective_and_gradient_match_v_identity():
    generator = torch.Generator().manual_seed(49)
    gamma = torch.tensor([0.9999, 0.5, 4.03583e-5])
    a = gamma.sqrt()[:, None, None, None]
    s = (1 - gamma).sqrt()[:, None, None, None]
    future = torch.rand((3, 4, 3, 3), generator=generator) * 2 - 1
    noise = torch.randn(future.shape, generator=generator)
    noisy = a * future + s * noise
    raw_v = torch.randn(future.shape, generator=generator).requires_grad_(True)
    history = torch.randn((3, 5, 3, 3), generator=generator)
    eps = prediction_epsilon(FixedOutput(raw_v), noisy, gamma, history)
    actual_loss = (eps - noise).square().mean()
    v_target = a * noise - s * future
    expected_loss = (gamma[:, None, None, None] * (raw_v - v_target).square()).mean()
    torch.testing.assert_close(actual_loss, expected_loss, atol=1e-7, rtol=2e-6)
    actual_gradient = torch.autograd.grad(actual_loss, raw_v)[0]
    expected_gradient = 2 * gamma[:, None, None, None] * (raw_v.detach() - v_target) / raw_v.numel()
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-9, rtol=3e-4)
    # A batch mean must not conceal a mismatch in the highest-noise item.
    torch.testing.assert_close(actual_gradient[-1], expected_gradient[-1], atol=1e-10, rtol=3e-3)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_conversion_keeps_float32_after_low_precision_network(dtype):
    noisy = torch.randn(2, 4, 4, 4)
    raw_v = torch.randn_like(noisy).to(dtype)
    gamma = torch.tensor([0.9, 4.03583e-5])
    history = torch.randn(2, 5, 4, 4)
    actual = prediction_epsilon(FixedOutput(raw_v), noisy, gamma, history)
    expected = ((1 - gamma).sqrt()[:, None, None, None] * noisy
                + gamma.sqrt()[:, None, None, None] * raw_v.float())
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_training_uses_injected_noise_and_same_gamma(monkeypatch):
    future = torch.full((3, 4, 3, 3), 0.3)
    history = torch.randn(3, 5, 3, 3)
    steps = torch.tensor([0, 500, 999])
    noise = torch.linspace(-1, 1, future.numel()).reshape_as(future)
    low = diffusion.alpha_bars[steps].float()
    high = diffusion.alpha_bars_prev[steps].float()
    expected_gamma = torch.lerp(low, high, torch.full_like(low, 0.4))
    monkeypatch.setattr(torch, "randint", lambda *args, **kwargs: steps)
    monkeypatch.setattr(torch, "rand_like", lambda x: torch.full_like(x, 0.4))
    monkeypatch.setattr(torch, "randn_like", lambda x: noise)
    offset = torch.nn.Parameter(torch.tensor(0.1))

    class OracleWithOffset:
        output_parameterization = "v"
        target_channels = 4

        def __call__(self, noisy, gamma, condition):
            assert condition is history
            torch.testing.assert_close(gamma, expected_gamma)
            a = gamma.sqrt()[:, None, None, None]
            s = (1 - gamma).sqrt()[:, None, None, None]
            torch.testing.assert_close(noisy, a * future + s * noise)
            return a * noise - s * future + offset

    loss = prediction_loss(OracleWithOffset(), future, history)
    expected = (expected_gamma * offset.square()).mean()
    torch.testing.assert_close(loss, expected, atol=1e-8, rtol=2e-5)
    loss.backward()
    torch.testing.assert_close(offset.grad, 2 * offset.detach() * expected_gamma.mean(), atol=1e-7, rtol=2e-5)


@pytest.fixture
def short_schedule(monkeypatch):
    # Include a substantially noisy terminal point while keeping the CPU check short.
    betas = torch.linspace(0.05, 0.8, 8, dtype=torch.float64)
    alphas = 1 - betas
    bars = alphas.cumprod(0)
    previous = torch.cat([torch.ones(1, dtype=bars.dtype), bars[:-1]])
    values = dict(num_diff_steps=8, betas=betas, alphas=alphas, alpha_bars=bars,
                  alpha_bars_prev=previous, sqrt_alpha_bars=bars.sqrt(),
                  sqrt_one_minus_alpha_bars=(1 - bars).sqrt(),
                  posterior_var=betas * (1 - previous) / (1 - bars))
    for name, value in values.items():
        monkeypatch.setattr(diffusion, name, value)
    monkeypatch.setattr(train, "ddpm_schedule", (8, betas[0].item(), betas[-1].item()))


@pytest.mark.parametrize("sampler,steps", [("ddpm", None), ("ddim", 4)])
def test_both_samplers_convert_v_and_keep_history(short_schedule, sampler, steps):
    future = torch.linspace(-0.8, 0.8, 2 * 4 * 3 * 3).reshape(2, 4, 3, 3)
    history = torch.randn(2, 5, 3, 3)
    history_before = history.clone()
    seen = []

    class Oracle:
        output_parameterization = "v"
        target_channels = 4

        def __call__(self, noisy, gamma, condition):
            assert condition is history
            seen.append(gamma.clone())
            a = gamma.sqrt()[:, None, None, None]
            s = (1 - gamma).sqrt()[:, None, None, None]
            # Known clean map is used only by this synthetic oracle, never a real sampler.
            return (a * noisy - future) / s

    torch.manual_seed(11)
    actual = prediction_sample(Oracle(), history, sampler=sampler, sampling_steps=steps, eta=0.0)
    torch.testing.assert_close(actual, future, atol=3e-6, rtol=3e-6)
    assert actual.shape == future.shape
    assert torch.equal(history, history_before)
    indices = list(range(7, -1, -1)) if sampler == "ddpm" else [7, 5, 2, 0]
    expected_gamma = diffusion.alpha_bars[indices].float()[:, None].expand(-1, 2)
    torch.testing.assert_close(torch.stack(seen), expected_gamma)


def test_ddim40_matches_direct_v_equations():
    history = torch.randn(2, 5, 3, 3)

    class VModel:
        output_parameterization = "v"
        target_channels = 1

        def __call__(self, noisy, gamma, condition):
            return 0.15 * torch.tanh(noisy) + 0.2 * condition[:, -1:]

    model = VModel()
    torch.manual_seed(252)
    state = torch.randn(2, 1, 3, 3)
    indices = torch.linspace(999, 0, 40, dtype=torch.float64).round().long().tolist()
    for t, previous in zip(indices, indices[1:] + [-1]):
        gamma = diffusion.alpha_bars[t].float()
        a, s = gamma.sqrt(), (1 - gamma).sqrt()
        v = model(state, gamma.expand(2), history)
        clean = a * state - s * v
        eps = s * state + a * v
        if previous == -1:
            state = clean
        else:
            previous_gamma = diffusion.alpha_bars[previous].float()
            state = previous_gamma.sqrt() * clean + (1 - previous_gamma).sqrt() * eps
    torch.manual_seed(252)
    actual = prediction_sample(model, history, sampler="ddim", sampling_steps=40, eta=0.0)
    torch.testing.assert_close(actual, state, atol=3e-5, rtol=3e-5)


def test_legacy_epsilon_has_unchanged_loss_and_sampling(short_schedule):
    future = torch.randn(2, 4, 3, 3)
    history = torch.randn(2, 5, 3, 3)

    class LegacyEpsilon:
        # Old callers need not provide output_parameterization.
        target_channels = 4

        def __call__(self, noisy, gamma, condition):
            return 0.05 * noisy + 0.02 * condition[:, -1:]

    model = LegacyEpsilon()
    torch.manual_seed(91)
    expected_loss = restore_loss(model, future, history)
    torch.manual_seed(91)
    actual_loss = prediction_loss(model, future, history)
    torch.testing.assert_close(actual_loss, expected_loss, atol=0, rtol=0)
    for sampler, steps in [("ddim", 4), ("ddpm", None)]:
        torch.manual_seed(74)
        expected = restore_sample(model, history, sampler=sampler, sampling_steps=steps)
        torch.manual_seed(74)
        actual = prediction_sample(model, history, sampler=sampler, sampling_steps=steps)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_invalid_output_mode_and_shape_are_rejected():
    settings = dict(resolution=8, base_channels=32, channel_mult=(1, 2), num_res_blocks=1)
    with pytest.raises(ValueError):
        PredictionUNet(output_parameterization="unknown", **settings)
    noisy, history, gamma = torch.randn(2, 1, 3, 3), torch.randn(2, 5, 3, 3), torch.full((2,), 0.5)
    with pytest.raises(ValueError):
        prediction_epsilon(FixedOutput(torch.zeros_like(noisy), "unknown"), noisy, gamma, history)
    with pytest.raises(ValueError):
        prediction_epsilon(FixedOutput(torch.zeros(2, 2, 3, 3)), noisy, gamma, history)


def write_forecast_csv(folder, count):
    folder.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp("2026-01-01T00:00:00Z")
    rows = []
    for index in range(count):
        timestamp = (start + timedelta(minutes=30 * index)).isoformat()
        filename = f"{index}.npy"
        np.save(folder / filename, np.full((1, 8, 8), index / 10, dtype=np.float32))
        rows.append((timestamp, filename, timestamp))
    path = folder / "maps.csv"
    pd.DataFrame(rows, columns=["timestamp", "path", "available_at"]).to_csv(path, index=False)
    return path


def test_d_checkpoint_roundtrip_and_epsilon_mode_rejection(tmp_path, short_schedule):
    training_csv = write_forecast_csv(tmp_path / "training", 7)
    history_csv = write_forecast_csv(tmp_path / "history", 3)
    options = dict(csv_path=str(training_csv), resolution=8, base_channels=32,
                   channel_mult=(1, 2), history_steps=3, future_steps=2, map_channels=1,
                   value_min=0, value_max=1, batch_size=2, epochs=None, warmup_steps=0,
                   device="cpu", amp=False, progress=False, output=str(tmp_path / "run"),
                   output_parameterization="v")
    checkpoint = train_prediction(PredictionTrainConfig(steps=1, **options))
    saved = train.load_checkpoint(checkpoint)
    assert saved["model_config"]["output_parameterization"] == "v"
    assert saved["training"]["output_parameterization"] == "v"
    checkpoint = train_prediction(PredictionTrainConfig(steps=2, resume=str(checkpoint), **options))
    assert train.load_checkpoint(checkpoint)["step"] == 2
    with pytest.raises(ValueError):
        train_prediction(PredictionTrainConfig(steps=3, resume=str(checkpoint),
                                              **dict(options, output_parameterization="epsilon")))
    output = tmp_path / "predictions"
    for weights in ("model", "ema"):
        records = infer_prediction(PredictionInferenceConfig(
            checkpoint=str(checkpoint), csv_path=str(history_csv), output=str(output / weights),
            origin_time="2026-01-01T01:00:00Z", samples=1, device="cpu", progress=False,
            weights=weights, sampler="ddim", sampling_steps=4))
        assert len(records) == 2
        for _, _, path, _ in records:
            forecast = np.load(output / weights / path)
            assert forecast.shape == (1, 8, 8) and np.isfinite(forecast).all()
    # Same tensors/shapes must not excuse contradictory semantic metadata.
    saved = train.load_checkpoint(checkpoint)
    saved["training"]["output_parameterization"] = "epsilon"
    inconsistent = tmp_path / "inconsistent.pt"
    torch.save(saved, inconsistent)
    with pytest.raises(ValueError):
        infer_prediction(PredictionInferenceConfig(checkpoint=str(inconsistent), device="cpu"))


def test_legacy_checkpoint_without_new_metadata_resumes_as_epsilon(tmp_path, short_schedule):
    csv_path = write_forecast_csv(tmp_path / "training", 7)
    history_csv = write_forecast_csv(tmp_path / "history", 3)
    options = dict(csv_path=str(csv_path), resolution=8, base_channels=32,
                   channel_mult=(1, 2), history_steps=3, future_steps=1, map_channels=1,
                   value_min=0, value_max=1, batch_size=2, epochs=None, warmup_steps=0,
                   device="cpu", amp=False, progress=False, output=str(tmp_path / "run"),
                   output_parameterization="epsilon")
    checkpoint = train_prediction(PredictionTrainConfig(steps=1, **options))
    saved = train.load_checkpoint(checkpoint)
    # Reproduce the old public main checkpoint schema, not merely a new epsilon file.
    saved["model_config"].pop("output_parameterization", None)
    saved["training"].pop("output_parameterization", None)
    saved["training"].pop("loss_objective", None)
    torch.save(saved, checkpoint)
    with pytest.raises(ValueError):
        train_prediction(PredictionTrainConfig(steps=2, resume=str(checkpoint),
                                              **dict(options, output_parameterization="v")))
    # Inference and continuation must both retain the old epsilon interpretation.
    records = infer_prediction(PredictionInferenceConfig(
        checkpoint=str(checkpoint), csv_path=str(history_csv), output=str(tmp_path / "out"),
        origin_time="2026-01-01T01:00:00Z", device="cpu", progress=False,
        weights="model", sampler="ddim", sampling_steps=4))
    assert len(records) == 1
    checkpoint = train_prediction(PredictionTrainConfig(steps=2, resume=str(checkpoint), **options))
    assert train.load_checkpoint(checkpoint)["step"] == 2
