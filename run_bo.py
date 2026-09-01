import os
from pathlib import Path

import hydra
import pandas as pd
import torch
from omegaconf import DictConfig

from kermut.bo import load_variant_pool, resolve_datasets, run_bo, summarize_trace
from kermut.data import prepare_GP_kwargs


def _cap_gpu_memory() -> None:
    """Limits this process to a share of its GPU, so that parallel sweeps leave headroom.

    Set by `run_all_bo.py` when it pins a job to a card; ignored when running by hand.
    """
    fraction = os.environ.get("KERMUT_GPU_MEM_FRACTION")
    if fraction is None or not torch.cuda.is_available():
        return
    torch.cuda.set_per_process_memory_fraction(float(fraction))
    print(f"Capped GPU memory at {float(fraction):.0%} of the visible device")


def _run_single_dms(cfg: DictConfig, DMS_id: str, target_seq: str) -> None:
    out_path = Path(cfg.output_folder) / cfg.kernel.name / cfg.bo.acquisition / f"{DMS_id}.csv"
    if out_path.exists() and not cfg.overwrite:
        print(f"Results exist, skipping (DMS ID: {DMS_id})")
        return

    # Loaded once and shared across replicates; the seed only affects the loop itself.
    pool = load_variant_pool(cfg, DMS_id)
    gp_inputs = prepare_GP_kwargs(cfg, DMS_id, target_seq)
    print(f"Pool: {len(pool)} variants, best achievable y = {pool.y.max().item():.3f}")

    traces = []
    for replicate in range(cfg.n_replicates):
        seed = cfg.seed + replicate
        df_trace = run_bo(
            cfg=cfg,
            DMS_id=DMS_id,
            target_seq=target_seq,
            seed=seed,
            pool=pool,
            gp_inputs=gp_inputs,
        )
        traces.append(df_trace)

        final = df_trace.iloc[-1]
        print(
            f"seed {seed}: best y = {final['y_best']:.3f} "
            f"(regret {final['regret']:.3f}) after {len(df_trace)} measurements"
        )

    df_out = pd.concat(traces, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(out_path, index=False)

    df_summary = summarize_trace(df_out)
    summary_path = out_path.with_name(f"{DMS_id}_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Wrote {out_path} and {summary_path}")


@hydra.main(
    version_base=None,
    config_path="kermut/hydra_configs",
    config_name="bo",
)
def main(cfg: DictConfig) -> None:
    _cap_gpu_memory()
    datasets = resolve_datasets(cfg)
    for i, (DMS_id, target_seq) in enumerate(datasets):
        print(f"--- ({i + 1}/{len(datasets)}) {DMS_id} ---", flush=True)
        _run_single_dms(cfg, DMS_id, target_seq)


if __name__ == "__main__":
    main()
