"""Shared paths and constants.

theta0 = Qwen2.5-Coder-3B is the base both specialists descend from; theta_TR is moreover an update of theta_code (see README, Model lineage)
(results/compat_scan.json: ||Coder-Instruct - Coder||/||Coder|| = 0.026, whereas ||Coder - Qwen2.5-3B||/||Qwen2.5-3B|| = 0.93).
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("TRM_ROOT", Path(__file__).resolve().parent.parent))
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))
MERGED, RESULTS, BENCH, LOGS, CONFIGS = (ROOT / d for d in ("merged_models", "results", "benchmarks", "logs", "configs"))
for _dir in (MERGED, RESULTS, BENCH, LOGS, CONFIGS):
    _dir.mkdir(exist_ok=True)

BASE_ID = "Qwen/Qwen2.5-Coder-3B"             # theta0
CODE_ID = "Qwen/Qwen2.5-Coder-3B-Instruct"    # theta_code (B1)
TR_DIR = MERGED / "zero9_tr"                  # theta_TR (B2): zero9tech/Qwen2.5-Coder-3B-Data-Science-Insight-TR-7.6K

N_LAYERS = 36
N_BLOCKS = 6                                  # the chromosome has 6 genes, each covering 6 contiguous layers

# Models evaluated on HumanEvalPlus-TR: label -> (display name, path / HF id).
# M1 is built from configs/slerp.yml (bash scripts/run_merges.sh slerp).
MODELS = {
    "B1": ("Qwen-Coder (B1)", CODE_ID),
    "B2": ("Zero9-TR (B2)", str(TR_DIR)),
    "M1": ("SLERP t=0.5 (M1)", str(MERGED / "slerp")),
    "M2": ("E-Merge CMA-ES (M2)", str(MERGED / "evo")),
    "M2n": ("E-Merge norm-balanced (M2n)", str(MERGED / "evo_n")),
}
