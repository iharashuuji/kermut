from pathlib import Path
from typing import Dict

import numpy as np
import torch

from omegaconf import DictConfig

from ._tokenizer import Tokenizer


def prepare_GP_kwargs(cfg: DictConfig, DMS_id: str, wt_sequence: str) -> Dict:
    if not cfg.kernel.use_structure_kernel:
        return {}

    # Composite configs nest the structure kernel; single-kernel configs define it as `kernel`.
    structure_cfg = cfg.kernel.get("structure_kernel", None) or cfg.kernel.kernel

    if DMS_id == "BRCA2_HUMAN_Erwood_2022_HEK293T":
        structure_cfg.use_distance_comparison = False

    inputs = {}
    tokenizer = Tokenizer()
    wt_toks = tokenizer(wt_sequence)
    inputs["wt_sequence"] = wt_toks
    if structure_cfg.use_site_comparison or structure_cfg.use_mutation_comparison:
        conditional_probs = np.load(Path(cfg.data.paths.conditional_probs) / f"{DMS_id}.npy")
        inputs["conditional_probs"] = torch.tensor(conditional_probs).float()
    if structure_cfg.use_distance_comparison:
        coords = np.load(Path(cfg.data.paths.coords) / f"{DMS_id}.npy")
        inputs["coords"] = torch.tensor(coords).float()

    return inputs
