"""BO on GB1 with a plain GP over ESM-2 embeddings (no Kermut composite kernel, no zero-shot
mean). Isolates the effect of the input representation (ESM-2 embedding vs one-hot) from
everything else Kermut adds (structure kernel, zero-shot mean, ARD, etc).

Reuses the ESM-2 embeddings Kermut already precomputed (data/embeddings/substitutions_singles/
ESM2/<DMS_id>.h5) so nothing needs to be recomputed. The GP itself is a single ScaleKernel(RBF)
over the 1280-d mean-pooled embedding, trained from scratch each round on the observed subset,
same as kermut.bo._loop.run_bo but without any Kermut-specific machinery.

Usage:
    python scripts/run_esm2_embedding_bo.py --dataset GB1_FLIP_sampled --n-init 30 \
        --n-rounds 20 --batch-size 5 --n-replicates 50 --seed 1 \
        --out results_esm2_embedding_ei.csv
"""

import argparse
from pathlib import Path

import gpytorch
import h5py
import numpy as np
import pandas as pd
import torch
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.likelihoods import GaussianLikelihood
from gpytorch.means import ConstantMean
from gpytorch.mlls import ExactMarginalLogLikelihood
from gpytorch.models import ExactGP
from tqdm import trange

REPO_ROOT = Path(__file__).resolve().parents[1]


class EmbeddingGP(ExactGP):
    def __init__(self, train_x, train_y, likelihood, ard_num_dims=None):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel(ard_num_dims=ard_num_dims))

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), self.covar_module(x))


def expected_improvement(mean: torch.Tensor, std: torch.Tensor, best_f: float) -> torch.Tensor:
    """Same closed form as kermut.bo.expected_improvement, kept local to avoid importing the
    Kermut package for a script whose point is to not use it."""
    std = std.clamp_min(1e-9)
    z = (mean - best_f) / std
    normal = torch.distributions.Normal(0.0, 1.0)
    return (mean - best_f) * normal.cdf(z) + std * normal.log_prob(z).exp()


def load_pool(dataset: str, embeddings_dir: Path, csv_path: Path):
    """Loads variants, fitness, and ESM-2 embeddings for one assay, dropping the wild type
    (fitness optimization has nothing to gain from re-measuring it) and aligning embeddings to
    the CSV's row order the same way kermut.data._prepare_GP_inputs does.
    """
    df = pd.read_csv(csv_path)
    with h5py.File(embeddings_dir / f"{dataset}.h5", "r") as h5f:
        embeddings = torch.tensor(np.asarray(h5f["embeddings"])).float()
        mutants = [m.decode("utf-8") for m in h5f["mutants"][:]]
    if embeddings.ndim == 3:
        embeddings = embeddings.mean(dim=1)

    keep = [m in df["mutant"].tolist() for m in mutants]
    embeddings = embeddings[keep]
    mutants = np.array(mutants)[keep]
    idx = [df["mutant"].tolist().index(m) for m in mutants]
    embeddings = embeddings[idx]
    df = df.iloc[idx].reset_index(drop=True)

    not_wt = (df["mutant"] != "WT").to_numpy()
    df = df[not_wt].reset_index(drop=True)
    embeddings = embeddings[torch.from_numpy(not_wt)]

    fitness = torch.tensor(df["DMS_score"].to_numpy(), dtype=torch.float32)
    return df["mutant"].to_numpy(), fitness, embeddings


def fit_gp(train_x, train_y, ard: bool, lr: float, n_steps: int):
    likelihood = GaussianLikelihood()
    model = EmbeddingGP(
        train_x, train_y, likelihood, ard_num_dims=train_x.shape[-1] if ard else None
    )
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    mll = ExactMarginalLogLikelihood(likelihood, model)
    for _ in range(n_steps):
        optimizer.zero_grad()
        loss = -mll(model(train_x), train_y)
        loss.backward()
        optimizer.step()
    model.eval()
    likelihood.eval()
    return model, likelihood


def run_bo(embeddings, fitness, mutants, n_init, n_rounds, batch_size, ard, lr, n_steps, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    n = embeddings.shape[0]
    observed = rng.choice(n, size=n_init, replace=False)
    is_candidate = np.ones(n, dtype=bool)
    is_candidate[observed] = False

    records = [
        {
            "round": 0,
            "mutant": mutants[i],
            "y": float(fitness[i]),
            "y_pred": np.nan,
            "y_std": np.nan,
        }
        for i in observed
    ]

    for round_idx in range(1, n_rounds + 1):
        candidates = np.flatnonzero(is_candidate)
        if len(candidates) == 0:
            break
        batch = min(batch_size, len(candidates))

        train_idx = torch.as_tensor(observed, dtype=torch.long)
        y_train = fitness[train_idx]
        y_mean, y_std = y_train.mean(), y_train.std().clamp_min(1e-6)
        y_train_std = (y_train - y_mean) / y_std

        model, likelihood = fit_gp(embeddings[train_idx], y_train_std, ard, lr, n_steps)

        candidate_idx = torch.as_tensor(candidates, dtype=torch.long)
        with torch.no_grad():
            dist = likelihood(model(embeddings[candidate_idx]))
            mean = dist.mean * y_std + y_mean
            std = dist.variance.clamp_min(1e-12).sqrt() * y_std

        ei = expected_improvement(mean, std, best_f=y_train.max().item())
        selected = torch.topk(ei, k=batch).indices.numpy()
        selected_pool_idx = candidates[selected]

        mean_np, std_np = mean.numpy(), std.numpy()
        for local_i, pool_i in zip(selected, selected_pool_idx):
            records.append(
                {
                    "round": round_idx,
                    "mutant": mutants[pool_i],
                    "y": float(fitness[pool_i]),
                    "y_pred": float(mean_np[local_i]),
                    "y_std": float(std_np[local_i]),
                }
            )

        observed = np.concatenate([observed, selected_pool_idx])
        is_candidate[selected_pool_idx] = False

    df = pd.DataFrame(records)
    df["y_best"] = df["y"].cummax()
    df["n_measured"] = np.arange(1, len(df) + 1)
    return df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="GB1_FLIP_sampled")
    parser.add_argument(
        "--csv", default=str(REPO_ROOT / "data/substitutions_singles/GB1_FLIP_sampled.csv")
    )
    parser.add_argument(
        "--embeddings-dir", default=str(REPO_ROOT / "data/embeddings/substitutions_singles/ESM2")
    )
    parser.add_argument("--n-init", type=int, default=30)
    parser.add_argument("--n-rounds", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--n-replicates", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ard", action="store_true", help="Per-dimension lengthscale (1280-d)")
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--n-steps", type=int, default=150)
    parser.add_argument("--out", default=str(REPO_ROOT / "results_esm2_embedding_ei.csv"))
    args = parser.parse_args()

    mutants, fitness, embeddings = load_pool(
        args.dataset, Path(args.embeddings_dir), Path(args.csv)
    )
    print(
        f"Pool: {len(mutants)} variants, embedding dim {embeddings.shape[-1]}, "
        f"best achievable y = {fitness.max().item():.3f}"
    )

    frames = []
    for replicate in trange(args.n_replicates, desc="seeds"):
        seed = args.seed + replicate
        df = run_bo(
            embeddings,
            fitness,
            mutants,
            n_init=args.n_init,
            n_rounds=args.n_rounds,
            batch_size=args.batch_size,
            ard=args.ard,
            lr=args.lr,
            n_steps=args.n_steps,
            seed=seed,
        )
        df["seed"] = seed
        frames.append(df)

    df_out = pd.concat(frames, ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(args.out, index=False)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
