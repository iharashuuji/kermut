"""Runs the BO loop on a synthetic assay.

The point is to exercise the full loop (GP instantiation, marginal likelihood optimization,
pooled prediction, acquisition, bookkeeping) for every kernel configuration without needing
the precomputed ESM-2 / ProteinMPNN resources.
"""

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize

from kermut.bo import VariantPool, run_bo
from kermut.constants import ALPHABET
from kermut.data import Tokenizer

SEQ_LEN = 12
N_VARIANTS = 40


def _synthetic_pool(rng: np.random.Generator, embedding_dim: int = 8) -> tuple:
    wt_sequence = "".join(rng.choice(list(ALPHABET), size=SEQ_LEN))
    tokenizer = Tokenizer()

    sequences, mutants, n_mutations = [], [], []
    for _ in range(N_VARIANTS):
        n_mut = int(rng.integers(1, 3))
        positions = rng.choice(SEQ_LEN, size=n_mut, replace=False)
        seq = list(wt_sequence)
        substitutions = []
        for pos in positions:
            alternatives = [aa for aa in ALPHABET if aa != wt_sequence[pos]]
            new_aa = rng.choice(alternatives)
            seq[pos] = new_aa
            substitutions.append(f"{wt_sequence[pos]}{pos + 1}{new_aa}")
        sequences.append("".join(seq))
        mutants.append(":".join(substitutions))
        n_mutations.append(n_mut)

    df = pd.DataFrame({"mutant": mutants, "n_mutations": n_mutations})
    pool = VariantPool(
        df=df,
        y=torch.tensor(rng.normal(size=N_VARIANTS), dtype=torch.float32),
        x_toks=tokenizer(sequences),
        x_embed=torch.tensor(rng.normal(size=(N_VARIANTS, embedding_dim)), dtype=torch.float32),
        x_zero_shot=torch.tensor(rng.normal(size=N_VARIANTS), dtype=torch.float32),
    )

    probs = rng.random((SEQ_LEN, 20))
    gp_inputs = {
        "wt_sequence": tokenizer(wt_sequence),
        "conditional_probs": torch.tensor(probs / probs.sum(axis=1, keepdims=True)).float(),
        "coords": torch.tensor(rng.normal(size=(SEQ_LEN, 3))).float(),
    }
    return pool, gp_inputs


def _cfg(kernel: str, acquisition: str, **overrides):
    with initialize(version_base=None, config_path="../kermut/hydra_configs"):
        return compose(
            config_name="bo",
            overrides=[
                f"kernel={kernel}",
                f"bo.acquisition={acquisition}",
                "use_gpu=false",
                "bo.n_rounds=2",
                "bo.n_init=5",
                "bo.batch_size=2",
                "bo.init_strategy=random",
                "bo.progress_bar=false",
                "optim.n_steps=2",
                *[f"{key}={value}" for key, value in overrides.items()],
            ],
        )


@pytest.mark.parametrize(
    "kernel,acquisition",
    [
        ("kermut", "ei"),  # composite kernel with zero-shot mean
        ("kermut_d_only", "ei"),  # single structure kernel with constant mean
        ("kermut_constant_mean", "ucb"),
        ("kermut", "random"),
    ],
)
def test_loop_measures_distinct_variants(kernel: str, acquisition: str):
    pool, gp_inputs = _synthetic_pool(np.random.default_rng(0))
    cfg = _cfg(kernel, acquisition)

    df_trace = run_bo(cfg, "synthetic", "", seed=0, pool=pool, gp_inputs=gp_inputs)

    n_expected = cfg.bo.n_init + cfg.bo.n_rounds * cfg.bo.batch_size
    assert len(df_trace) == n_expected
    # A variant is never measured twice.
    assert df_trace["mutant"].nunique() == n_expected
    assert df_trace["y_best"].is_monotonic_increasing
    assert np.isclose(df_trace["y_best"].iloc[-1], df_trace["y"].max())
    assert df_trace.loc[df_trace["round"] > 0, "acquisition"].notna().all()


def test_zero_shot_penalty_changes_selection():
    pool, gp_inputs = _synthetic_pool(np.random.default_rng(1))
    kwargs = dict(pool=pool, gp_inputs=gp_inputs)

    plain = run_bo(_cfg("kermut", "ei"), "synthetic", "", seed=0, **kwargs)
    # A large lambda makes the zero-shot term dominate the posterior-driven EI.
    penalized = run_bo(
        _cfg("kermut", "ei", **{"bo.lambda_zero_shot": 100.0}),
        "synthetic",
        "",
        seed=0,
        **kwargs,
    )

    acquired = penalized.loc[penalized["round"] > 0, "mutant"]
    assert plain.loc[plain["round"] > 0, "mutant"].tolist() != acquired.tolist()

    # The highest-scoring candidates under the zero-shot model are picked first.
    zero_shot = pd.Series(pool.x_zero_shot.numpy(), index=pool.df["mutant"])
    initial = set(penalized.loc[penalized["round"] == 0, "mutant"])
    best_available = zero_shot.drop(index=list(initial)).nlargest(2).index.tolist()
    assert sorted(acquired.head(2)) == sorted(best_available)


def test_max_hamming_distance_restricts_pool():
    from kermut.bo import select_initial_observations

    pool, _ = _synthetic_pool(np.random.default_rng(2))
    cfg = _cfg("kermut", "ei", **{"bo.init_strategy": "singles"})

    idx = select_initial_observations(cfg, pool, np.random.default_rng(0))
    assert (pool.n_mutations[idx] == 1).all()
