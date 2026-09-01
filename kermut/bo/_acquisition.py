import math
from typing import Optional

import torch
from torch import Tensor

_SQRT_2 = math.sqrt(2.0)
_SQRT_2PI = math.sqrt(2.0 * math.pi)

ACQUISITION_NAMES = ("ei", "pi", "ucb", "greedy", "random")


def _standard_normal_cdf(z: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(z / _SQRT_2))


def _standard_normal_pdf(z: Tensor) -> Tensor:
    return torch.exp(-0.5 * z**2) / _SQRT_2PI


def expected_improvement(mean: Tensor, std: Tensor, best_f: float, xi: float = 0.0) -> Tensor:
    """EI(x) = (mu - f+ - xi) * Phi(z) + sigma * phi(z),  z = (mu - f+ - xi) / sigma.

    Args:
        mean: Posterior mean of the candidates.
        std: Posterior standard deviation of the candidates.
        best_f: Best observed target so far (in the same units as `mean`).
        xi: Exploration offset. Larger values discourage exploitation of the incumbent.
    """
    std = std.clamp_min(1e-9)
    improvement = mean - best_f - xi
    z = improvement / std
    return improvement * _standard_normal_cdf(z) + std * _standard_normal_pdf(z)


def probability_of_improvement(mean: Tensor, std: Tensor, best_f: float, xi: float = 0.0) -> Tensor:
    """PI(x) = Phi((mu - f+ - xi) / sigma)."""
    std = std.clamp_min(1e-9)
    return _standard_normal_cdf((mean - best_f - xi) / std)


def upper_confidence_bound(mean: Tensor, std: Tensor, beta: float = 2.0) -> Tensor:
    """UCB(x) = mu + beta * sigma."""
    return mean + beta * std


def compute_acquisition(
    name: str,
    mean: Tensor,
    std: Tensor,
    best_f: float,
    xi: float = 0.0,
    beta: float = 2.0,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Dispatches to the acquisition function given by `name`.

    All acquisition functions are evaluated in the units of `mean`/`std`, i.e. on the
    standardized targets used to fit the GP. `random` ignores the posterior entirely and
    serves as the baseline that a working BO loop has to beat.
    """
    match name:
        case "ei":
            return expected_improvement(mean, std, best_f, xi)
        case "pi":
            return probability_of_improvement(mean, std, best_f, xi)
        case "ucb":
            return upper_confidence_bound(mean, std, beta)
        case "greedy":
            return mean
        case "random":
            values = torch.rand(mean.shape, generator=generator)
            return values.to(mean.device)
        case _:
            raise ValueError(
                f"Unknown acquisition function: {name}. Use one of {ACQUISITION_NAMES}"
            )


def apply_zero_shot_penalty(
    acquisition_values: Tensor,
    zero_shot: Optional[Tensor],
    lambda_zero_shot: float = 0.0,
    standardize: bool = True,
) -> Tensor:
    """alpha(x) = acq(x) + lambda * zero_shot(x).

    The zero-shot score (e.g., the ESM-2 log-likelihood ratio, i.e. DeltaLogP) enters the
    acquisition as an additive naturalness term. Its raw scale is unrelated to that of the
    standardized targets, so `standardize` rescales it to zero mean / unit variance over the
    candidate set, which keeps `lambda_zero_shot` interpretable across assays.
    """
    if lambda_zero_shot == 0.0 or zero_shot is None:
        return acquisition_values

    zero_shot = zero_shot.to(acquisition_values.device).float()
    if standardize:
        std = zero_shot.std()
        if torch.isfinite(std) and std > 0:
            zero_shot = (zero_shot - zero_shot.mean()) / std
    return acquisition_values + lambda_zero_shot * zero_shot
