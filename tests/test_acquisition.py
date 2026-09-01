"""Checks the closed-form acquisition functions against Monte Carlo estimates."""

import torch

from kermut.bo import (
    apply_zero_shot_penalty,
    compute_acquisition,
    expected_improvement,
    probability_of_improvement,
    upper_confidence_bound,
)


def _mc_reference(mean, std, best_f, xi, n_samples=2_000_000):
    generator = torch.Generator().manual_seed(0)
    samples = mean.unsqueeze(-1) + std.unsqueeze(-1) * torch.randn(
        (*mean.shape, n_samples), generator=generator
    )
    improvement = (samples - best_f - xi).clamp_min(0.0)
    return improvement.mean(dim=-1), (samples > best_f + xi).float().mean(dim=-1)


def test_ei_and_pi_match_monte_carlo():
    mean = torch.tensor([-1.0, 0.0, 0.5, 2.0])
    std = torch.tensor([0.1, 1.0, 0.3, 2.0])
    best_f, xi = 0.5, 0.01

    ei_mc, pi_mc = _mc_reference(mean, std, best_f, xi)
    assert torch.allclose(expected_improvement(mean, std, best_f, xi), ei_mc, atol=5e-3)
    assert torch.allclose(probability_of_improvement(mean, std, best_f, xi), pi_mc, atol=5e-3)


def test_ei_is_zero_for_hopeless_candidates():
    mean = torch.tensor([-10.0])
    std = torch.tensor([1e-6])
    assert expected_improvement(mean, std, best_f=0.0).item() < 1e-12


def test_ucb_and_dispatch():
    mean = torch.tensor([0.0, 1.0])
    std = torch.tensor([1.0, 2.0])
    assert torch.allclose(upper_confidence_bound(mean, std, beta=2.0), torch.tensor([2.0, 5.0]))
    assert torch.allclose(
        compute_acquisition("ucb", mean, std, best_f=0.0, beta=2.0), torch.tensor([2.0, 5.0])
    )
    assert torch.allclose(compute_acquisition("greedy", mean, std, best_f=0.0), mean)


def test_zero_shot_penalty_is_additive_and_scale_free():
    acq = torch.zeros(3)
    zero_shot = torch.tensor([-100.0, 0.0, 100.0])

    assert torch.allclose(apply_zero_shot_penalty(acq, zero_shot, 0.0), acq)

    penalized = apply_zero_shot_penalty(acq, zero_shot, lambda_zero_shot=1.0, standardize=True)
    assert penalized.argmax().item() == 2
    # Standardization makes the penalty invariant to the scale of the zero-shot scores.
    rescaled = apply_zero_shot_penalty(acq, 3.0 * zero_shot, lambda_zero_shot=1.0, standardize=True)
    assert torch.allclose(penalized, rescaled, atol=1e-5)
