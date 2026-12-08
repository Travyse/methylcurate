# /// script
# requires-python = ">=3.11"
# ///
"""Build the CorticalAge and PCBrainAge model pickles from the original clock sources.

Runs scripts/export_clock_data.R to flatten the R data files shipped in
examples/CorticalClock and examples/calcPCBrainAge, assembles the
methylcurate clock model objects, and writes their pickled state to
data/corticalage_model.pkl and data/pcbrainage_model.pkl.

The CorticalAge intercept is not stored in a data file; it is the constant
hardcoded in the original CorticalClock.r prediction script
(examples/CorticalClock/PredCorticalAge/CorticalClock.r) and matches the
default in methylcurate.tools.clocks.clock_models.CorticalAge.

Usage (from the repository root):

    mamba run -n dnam-aging-agentic-ai PYTHONPATH=backend python scripts/build_clock_models.py
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "backend"))

from methylcurate.tools.clocks.clock_models import CorticalAge, PCBrainAge  # noqa: E402

CORTICALAGE_COEFS_PATH = REPO_ROOT / "examples" / "CorticalClock" / "PredCorticalAge" / "CorticalClockCoefs.txt"
CORTICALAGE_INTERCEPT = 0.577682570446177
CORTICALAGE_PROBE_COUNT = 347
PCBRAINAGE_CPG_COUNT = 357_852
PCBRAINAGE_PC_COUNT = 15


def export_clock_data(repo_root: Path, out_dir: Path) -> None:
    """Run scripts/export_clock_data.R to flatten the original R data files.

    Args:
        repo_root: Repository root containing the examples/ directory.
        out_dir: Directory where the exported CSV files are written.
    """
    rscript = shutil.which("Rscript")
    if rscript is None:
        raise SystemExit("Rscript not found on PATH; R is required to read the original .rda/.rdat files.")
    script = repo_root / "scripts" / "export_clock_data.R"
    subprocess.run([rscript, str(script), str(repo_root), str(out_dir)], check=True)


def build_corticalage(export_dir: Path) -> CorticalAge:
    """Assemble the CorticalAge model from the exported clock data.

    Args:
        export_dir: Directory with the output of scripts/export_clock_data.R.

    Returns:
        A validated CorticalAge model instance.
    """
    coefs = pd.read_csv(CORTICALAGE_COEFS_PATH, sep=r"\s+", index_col="probe")
    if len(coefs) != CORTICALAGE_PROBE_COUNT:
        raise ValueError(f"Expected {CORTICALAGE_PROBE_COUNT} CorticalAge probes, found {len(coefs)}.")
    if not coefs.index.is_unique:
        raise ValueError("CorticalAge coefficient probes contain duplicates.")

    ref = pd.read_csv(export_dir / "ref_dnam_brain.csv", index_col="cpg")["ref_mean"]
    default_imputation = ref.reindex(coefs.index).to_frame().T
    n_missing = int(default_imputation.isna().to_numpy().sum())
    if n_missing:
        raise ValueError(f"Reference DNAm values missing for {n_missing} CorticalAge probes.")

    return CorticalAge(coefs=coefs, intercept=CORTICALAGE_INTERCEPT, default_imputation=default_imputation)


def build_pcbrainage(export_dir: Path) -> PCBrainAge:
    """Assemble the PCBrainAge model from the exported clock data.

    Args:
        export_dir: Directory with the output of scripts/export_clock_data.R.

    Returns:
        A validated PCBrainAge model instance.
    """
    rotation = pd.read_csv(export_dir / "pcbrainage_rotation.csv", index_col="cpg")
    if rotation.shape != (PCBRAINAGE_CPG_COUNT, PCBRAINAGE_PC_COUNT):
        raise ValueError(f"Expected rotation of shape ({PCBRAINAGE_CPG_COUNT}, {PCBRAINAGE_PC_COUNT}), found {rotation.shape}.")
    if not rotation.index.is_unique:
        raise ValueError("PCBrainAge rotation CpGs contain duplicates.")

    center = pd.read_csv(export_dir / "pcbrainage_center.csv", index_col="cpg")["center"].reindex(rotation.index)
    n_missing = int(center.isna().sum())
    if n_missing:
        raise ValueError(f"Centering values missing for {n_missing} PCBrainAge CpGs.")

    coefs = pd.read_csv(export_dir / "pcbrainage_coefs.csv")["coef"].to_numpy(dtype=np.float64)
    if coefs.shape != (PCBRAINAGE_PC_COUNT,):
        raise ValueError(f"Expected {PCBRAINAGE_PC_COUNT} PC coefficients, found {coefs.shape}.")

    intercept = float(pd.read_csv(export_dir / "pcbrainage_intercept.csv")["intercept"].iloc[0])

    imputation = pd.read_csv(export_dir / "pcbrainage_imputation.csv", index_col="cpg")["ref_mean"]
    default_imputation = imputation.reindex(rotation.index).to_frame().T
    n_missing = int(default_imputation.isna().to_numpy().sum())
    if n_missing:
        raise ValueError(f"Imputation values missing for {n_missing} PCBrainAge CpGs.")

    return PCBrainAge(
        rotation=rotation,
        center=center,
        coefs=coefs,
        intercept=intercept,
        default_imputation=default_imputation,
    )


def _smoke_check(model: CorticalAge | PCBrainAge, name: str) -> None:
    """Predict on a tiny synthetic matrix to verify a loaded model works.

    Only a handful of required CpGs are provided so the imputation fallback
    fills the remaining columns from default_imputation.

    Args:
        model: Loaded clock model instance.
        name: Expected prediction Series name.
    """
    rng = np.random.default_rng(0)
    n_samples = 3
    cpgs = model.required_cpgs[:5]
    dnam = pd.DataFrame(
        rng.random((n_samples, len(cpgs))),
        columns=cpgs,
        index=pd.Index([f"sample_{i}" for i in range(n_samples)]),
    )
    prediction = model.predict(dnam)
    assert isinstance(prediction, pd.Series)
    assert len(prediction) == n_samples
    assert prediction.name == name
    assert np.isfinite(prediction).all()


def main() -> int:
    """Build and write both clock model pickles."""
    parser = argparse.ArgumentParser(description="Build CorticalAge and PCBrainAge model pickles.")
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=None,
        help="Directory with existing export_clock_data.R output; skips the R export step.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory where the model pickles are written (defaults to <repo>/data).",
    )
    args = parser.parse_args()

    data_dir = args.data_dir if args.data_dir is not None else REPO_ROOT / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    if args.export_dir is not None:
        export_dir = args.export_dir
        models = (build_corticalage(export_dir), build_pcbrainage(export_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="methylcurate_clock_export_") as tmp:
            export_dir = Path(tmp)
            export_clock_data(REPO_ROOT, export_dir)
            models = (build_corticalage(export_dir), build_pcbrainage(export_dir))

    corticalage, pcbrainage = models
    corticalage_path = data_dir / "corticalage_model.pkl"
    pcbrainage_path = data_dir / "pcbrainage_model.pkl"
    corticalage.dump_state(corticalage_path)
    pcbrainage.dump_state(pcbrainage_path)
    print(f"Wrote {corticalage_path} ({corticalage_path.stat().st_size} bytes)")
    print(f"Wrote {pcbrainage_path} ({pcbrainage_path.stat().st_size} bytes)")

    _smoke_check(CorticalAge.load_state(corticalage_path), "corticalage")
    _smoke_check(PCBrainAge.load_state(pcbrainage_path), "pcbrainage")
    print("Smoke checks passed for both pickles.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
