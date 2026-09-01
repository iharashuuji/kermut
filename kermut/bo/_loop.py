from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from gpytorch.likelihoods import GaussianLikelihood
from omegaconf import DictConfig
from torch import Tensor
from tqdm import trange

from kermut.data import prepare_GP_kwargs
from kermut.gp import KermutGP, instantiate_gp, optimize_gp

from ._acquisition import apply_zero_shot_penalty, compute_acquisition
from ._pool import VariantPool, load_variant_pool, select_initial_observations


def _predict_pool(
    gp: KermutGP,
    likelihood: GaussianLikelihood,
    inputs: Tuple[Optional[Tensor], ...],
    chunk_size: int,
    use_observation_noise: bool,
) -> Tuple[Tensor, Tensor]:
    """Posterior mean and standard deviation over the candidates, in chunks.

    The candidate set is the whole assay, so the joint posterior is never formed: each chunk
    only needs the cross-covariance with the observed variants.
    """
    gp.eval()
    likelihood.eval()

    x_pool = tuple([x for x in inputs if x is not None])
    n = x_pool[0].size(0)
    means, stds = [], []

    with torch.no_grad():
        for start in range(0, n, chunk_size):
            chunk = tuple([x[start : start + chunk_size] for x in x_pool])
            dist = gp(*chunk)
            if use_observation_noise:
                dist = likelihood(dist)
            means.append(dist.mean)
            # StructureKernel does not implement a diag-only forward (it always returns the
            # full covariance), so `dist.variance` would hit gpytorch's diag-only fast path and
            # crash with a shape mismatch. Building the covariance matrix first and taking its
            # diagonal avoids that path, matching what kermut.gp.predict already does.
            stds.append(dist.covariance_matrix.diagonal().clamp_min(1e-12).sqrt())

    return torch.cat(means), torch.cat(stds)


def _standardize_targets(y: Tensor) -> Tuple[Tensor, float, float]:
    mean = y.mean().item()
    std = y.std().item()
    # A degenerate initial design (e.g. all-identical targets) must not divide by zero.
    if not np.isfinite(std) or std < 1e-8:
        std = 1.0
    return (y - mean) / std, mean, std


def run_bo(
    cfg: DictConfig,
    DMS_id: str,
    target_seq: str,
    seed: int,
    pool: Optional[VariantPool] = None,
    gp_inputs: Optional[Dict] = None,
) -> pd.DataFrame:
    """Runs one Bayesian optimization campaign on a single assay.

    Each round refits the Kermut GP on the variants measured so far, scores every remaining
    variant with the acquisition function, and "measures" the top `bo.batch_size` variants by
    revealing their recorded assay values.

    Args:
        cfg: Hydra config (see `kermut/hydra_configs/bo.yaml`).
        DMS_id: Assay identifier, used to locate variants, coordinates and probabilities.
        target_seq: Wild-type sequence of the assay.
        seed: Seed for the initial design, GP initialization and the `random` acquisition.
        pool: Preloaded search space. Loaded from disk when omitted.
        gp_inputs: Preloaded structure-kernel inputs. Loaded from disk when omitted.

    Returns:
        One row per measured variant, in acquisition order, with the round it was acquired in,
        its assay value, the running best, and the posterior it was selected under (`y_pred`
        and `y_std` are in assay units; `acquisition` is in standardized units).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    generator = torch.Generator().manual_seed(seed)

    if pool is None:
        pool = load_variant_pool(cfg, DMS_id)
    if gp_inputs is None:
        gp_inputs = prepare_GP_kwargs(cfg, DMS_id, target_seq)

    y_all = pool.y.detach().cpu().numpy()
    mutants = pool.df["mutant"].to_numpy()
    n_mutations = pool.n_mutations

    observed = select_initial_observations(cfg, pool, rng)
    is_candidate = np.ones(len(pool), dtype=bool)
    is_candidate[observed] = False

    records: List[Dict] = [
        {
            "seed": seed,
            "round": 0,
            "mutant": mutants[i],
            "n_mutations": int(n_mutations[i]),
            "y": float(y_all[i]),
            "y_pred": np.nan,
            "y_std": np.nan,
            "acquisition": np.nan,
        }
        for i in observed
    ]

    for round_idx in trange(
        1, cfg.bo.n_rounds + 1, disable=not cfg.bo.progress_bar, desc=f"BO ({DMS_id}, seed {seed})"
    ):
        candidates = np.flatnonzero(is_candidate)
        if len(candidates) == 0:
            break
        batch_size = min(cfg.bo.batch_size, len(candidates))

        train_idx = torch.as_tensor(observed, dtype=torch.long, device=pool.y.device)
        y_train, y_mean, y_std = _standardize_targets(pool.y[train_idx])
        train_inputs = pool.inputs(train_idx)

        gp, likelihood = instantiate_gp(
            cfg=cfg, train_inputs=train_inputs, train_targets=y_train, gp_inputs=gp_inputs
        )
        gp, likelihood = optimize_gp(
            gp=gp,
            likelihood=likelihood,
            train_inputs=train_inputs,
            train_targets=y_train,
            lr=cfg.optim.lr,
            n_steps=cfg.optim.n_steps,
            progress_bar=cfg.optim.progress_bar,
        )

        candidate_idx = torch.as_tensor(candidates, dtype=torch.long, device=pool.y.device)
        mean, std = _predict_pool(
            gp=gp,
            likelihood=likelihood,
            inputs=pool.inputs(candidate_idx),
            chunk_size=cfg.bo.predict_chunk_size,
            use_observation_noise=cfg.bo.use_observation_noise,
        )

        acquisition = compute_acquisition(
            name=cfg.bo.acquisition,
            mean=mean,
            std=std,
            best_f=y_train.max().item(),
            xi=cfg.bo.xi,
            beta=cfg.bo.beta,
            generator=generator,
        )
        acquisition = apply_zero_shot_penalty(
            acquisition_values=acquisition,
            zero_shot=None if pool.x_zero_shot is None else pool.x_zero_shot[candidate_idx],
            lambda_zero_shot=cfg.bo.lambda_zero_shot,
            standardize=cfg.bo.standardize_zero_shot,
        )

        # Batches are selected greedily: the GP is not refitted within a round, so a large
        # batch_size can pick near-duplicate variants.
        selected = torch.topk(acquisition, k=batch_size).indices.detach().cpu().numpy()
        selected_pool_idx = candidates[selected]

        mean_np = mean.detach().cpu().numpy()
        std_np = std.detach().cpu().numpy()
        acq_np = acquisition.detach().cpu().numpy()
        for local_idx, pool_idx in zip(selected, selected_pool_idx):
            records.append(
                {
                    "seed": seed,
                    "round": round_idx,
                    "mutant": mutants[pool_idx],
                    "n_mutations": int(n_mutations[pool_idx]),
                    "y": float(y_all[pool_idx]),
                    "y_pred": float(mean_np[local_idx] * y_std + y_mean),
                    "y_std": float(std_np[local_idx] * y_std),
                    "acquisition": float(acq_np[local_idx]),
                }
            )

        observed = np.concatenate([observed, selected_pool_idx])
        is_candidate[selected_pool_idx] = False

    df_trace = pd.DataFrame(records)
    df_trace["y_best"] = df_trace["y"].cummax()
    df_trace["regret"] = float(y_all.max()) - df_trace["y_best"]
    df_trace["DMS_id"] = DMS_id
    df_trace["acquisition_fn"] = cfg.bo.acquisition
    df_trace["kernel"] = cfg.kernel.name
    return df_trace


def summarize_trace(df_trace: pd.DataFrame) -> pd.DataFrame:
    """Best-so-far and regret at the end of each round, per seed."""
    grouped = df_trace.groupby(["seed", "round"], as_index=False).agg(
        n_measured=("y", "size"),
        y_round_max=("y", "max"),
        y_best=("y_best", "last"),
        regret=("regret", "last"),
    )
    grouped["n_measured"] = grouped.groupby("seed")["n_measured"].cumsum()
    return grouped
