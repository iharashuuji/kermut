from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch import Tensor

from kermut.data import prepare_GP_inputs


@dataclass
class VariantPool:
    """All variants of a single assay, i.e. the discrete search space of the BO loop.

    The oracle is a lookup in `y`: a variant is "measured" by revealing its recorded assay
    value. `df` keeps the original metadata (mutant strings, number of mutations).
    """

    df: pd.DataFrame
    y: Tensor
    x_toks: Tensor
    x_embed: Optional[Tensor]
    x_zero_shot: Optional[Tensor]

    def __len__(self) -> int:
        return len(self.df)

    @property
    def n_mutations(self) -> np.ndarray:
        return self.df["n_mutations"].to_numpy()

    def inputs(self, idx: Tensor) -> Tuple[Optional[Tensor], ...]:
        """Model inputs of a subset, in the (tokens, embeddings, zero-shot) order KermutGP expects."""
        return (
            self.x_toks[idx],
            None if self.x_embed is None else self.x_embed[idx],
            None if self.x_zero_shot is None else self.x_zero_shot[idx],
        )


def _n_mutations(mutants: pd.Series) -> pd.Series:
    return mutants.str.count(":").add(1).where(mutants.ne("WT"), 0)


def load_variant_pool(cfg: DictConfig, DMS_id: str) -> VariantPool:
    """Loads an assay as a BO search space.

    Two filters are applied on top of the standard Kermut inputs:
      - the wild type is dropped, since the structure kernel is only defined for variants
        with at least one mutation,
      - variants further than `bo.max_hamming_distance` from the wild type are removed, which
        is how the search space X = {x : HD(x, x_wt) <= k} is imposed.
    """
    df, y, x_toks, x_embed, x_zero_shot = prepare_GP_inputs(cfg, DMS_id)
    df = df.reset_index(drop=True)
    df = df.assign(n_mutations=_n_mutations(df["mutant"]))

    keep = df["n_mutations"] > 0
    max_hd = cfg.bo.max_hamming_distance
    if max_hd is not None:
        keep &= df["n_mutations"] <= max_hd
    if not keep.any():
        raise ValueError(f"No variants left after filtering (DMS ID: {DMS_id})")

    keep_idx = torch.tensor(np.flatnonzero(keep.to_numpy()), dtype=torch.long)
    df = df.loc[keep.to_numpy()].reset_index(drop=True)

    return VariantPool(
        df=df,
        y=y[keep_idx.to(y.device)],
        x_toks=x_toks[keep_idx.to(x_toks.device)],
        x_embed=None if x_embed is None else x_embed[keep_idx.to(x_embed.device)],
        x_zero_shot=(None if x_zero_shot is None else x_zero_shot[keep_idx.to(x_zero_shot.device)]),
    )


def select_initial_observations(
    cfg: DictConfig, pool: VariantPool, rng: np.random.Generator
) -> np.ndarray:
    """Chooses the variants that are measured before the first GP is fitted.

    Strategies:
        random: uniformly from the pool.
        singles: uniformly among single mutants, mimicking a real campaign that starts from
            characterized point mutants (falls back to the full pool if there are too few).
        zero_shot: the top-scoring variants under the zero-shot model, i.e. no assay
            measurement is spent on exploration before the loop starts.
    """
    n_init = cfg.bo.n_init
    if n_init >= len(pool):
        raise ValueError(f"n_init ({n_init}) must be smaller than the pool size ({len(pool)})")

    match cfg.bo.init_strategy:
        case "random":
            return rng.choice(len(pool), size=n_init, replace=False)
        case "singles":
            singles = np.flatnonzero(pool.n_mutations == 1)
            if len(singles) < n_init:
                return rng.choice(len(pool), size=n_init, replace=False)
            return rng.choice(singles, size=n_init, replace=False)
        case "zero_shot":
            if pool.x_zero_shot is None:
                raise ValueError(
                    "init_strategy=zero_shot requires kernel.use_zero_shot=true so that "
                    "zero-shot scores are loaded"
                )
            scores = pool.x_zero_shot.detach().cpu().numpy()
            return np.argsort(-scores)[:n_init]
        case _:
            raise ValueError(f"Unknown init strategy: {cfg.bo.init_strategy}")


def resolve_datasets(cfg: DictConfig) -> List[Tuple[str, str]]:
    """Returns (DMS_id, target_seq) pairs to run BO on, from the reference file."""
    df_ref = pd.read_csv(cfg.data.paths.reference_file)[["DMS_id", "target_seq"]]
    if cfg.dataset != "all":
        df_ref = df_ref[df_ref["DMS_id"] == cfg.dataset]
        if len(df_ref) == 0:
            raise ValueError(
                f"DMS ID '{cfg.dataset}' not found in {Path(cfg.data.paths.reference_file)}"
            )
    return list(df_ref.itertuples(index=False, name=None))
