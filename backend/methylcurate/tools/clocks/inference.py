__all__ = [
    "PACE_CLOCKS",
    "get_metadata_dataframe",
    "get_available_methylation_dataframe",
    "compute_age_acceleration",
    "get_dataset_predictions",
    "compute_mae",
    "compute_medae",
    "compute_pearson_r",
    "get_extraction_protocol",
    "get_harmonized_control_label",
    "make_internal_clock_predictions",
]

import json
import os
from collections.abc import Sequence
from functools import reduce
from typing import Any

import pandas as pd
import statsmodels.api as sm
from scipy import stats

from ...utils.helper import PROJECT_ROOT, load_metadata_aligned_methylation_data, read_feather
from .clock_models import CorticalAge, PCBrainAge

# Clocks that estimate a pace of aging rather than an age. Their predictions are
# rates (e.g. years of biological aging per chronological year), so absolute
# error against chronological age is meaningless and they are excluded from the
# benchmark accuracy metrics.
PACE_CLOCKS = frozenset({"dunedinpace"})


def get_extraction_protocol(accession_code: str, artifacts: list[Any]) -> Any:
    """
    Retrieve the metadata extraction protocol for a given accession code from a list of artifacts.

    Args:
        accession_code (str): The accession code for which to retrieve the extraction protocol.
        artifacts (List[Any]): A list of artifact references containing metadata.

    Returns:
        Any: The metadata extraction protocol.
    """
    extraction_protocol_artifact = next(
        (a for a in artifacts if a.kind == "metadata_extraction_protocol" and a.accession_code == accession_code), None
    )
    if extraction_protocol_artifact is None:
        raise ValueError("No metadata extraction protocol found")
    extraction_protocol = None
    with open(extraction_protocol_artifact.path) as f:
        extraction_protocol = json.load(f)
    return extraction_protocol


def _get_raw_control_value(extraction_protocol: Any) -> str | None:
    """Read the raw disease control value from the metadata extraction protocol.

    Args:
        extraction_protocol (Any): Metadata extraction protocol loaded from its artifact.

    Returns:
        The raw control value as it appeared in the GEO metadata, or None if absent.
    """
    if not isinstance(extraction_protocol, dict):
        return None
    control_value = extraction_protocol.get("disease_status", {}).get("extraction", {}).get("control_value", None)
    return control_value if control_value is not None else None


def _as_comparable_label(value: Any) -> str | None:
    """Normalize a label for comparison across str/numeric dtypes.

    Numeric control codings (e.g. control encoded as 1) may be parsed as int or
    float columns from CSV while the extraction protocol holds the same value as
    a string. This renders both sides as strings, collapsing whole-number floats
    (1.0) to integers ("1") so the comparison is dtype-insensitive.

    Args:
        value (Any): Label value from a protocol or mapping column.

    Returns:
        The label as a string, or None when the value is null.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def get_harmonized_control_label(accession_code: str, artifacts: list[Any], extraction_protocol: Any) -> str | None:
    """Resolve the healthy-control label used in prediction frames for a dataset.

    The extraction protocol stores the raw control value as it appeared in the
    GEO metadata, while prediction frames store harmonized disease labels. This
    maps the raw control value to its harmonized counterpart using the dataset's
    disease harmonization mapping artifact.

    Args:
        accession_code (str): The accession code for which to resolve the control label.
        artifacts (List[Any]): A list of artifact references containing the disease
            harmonization mapping.
        extraction_protocol (Any): Metadata extraction protocol loaded from its artifact.

    Returns:
        The harmonized control label matching the "Disease_Status" column of the
        prediction frame, or the raw control value when no mapping applies, or
        None when the protocol has no control value.
    """
    control_value = _get_raw_control_value(extraction_protocol)
    if control_value is None:
        return None
    artifact = next(
        (
            a
            for a in artifacts
            if getattr(a, "kind", None) == "disease_harmonization_mapping" and getattr(a, "accession_code", None) == accession_code
        ),
        None,
    )
    if artifact is None:
        return control_value
    mapping = pd.read_csv(artifact.path, index_col=0)
    if "original_label" not in mapping.columns or "harmonized_label" not in mapping.columns:
        return control_value
    normalized_original = mapping["original_label"].map(_as_comparable_label)
    normalized_control = _as_comparable_label(control_value)
    matches = mapping.loc[normalized_original == normalized_control, "harmonized_label"]
    if matches.empty or pd.isna(matches.iloc[0]):
        return control_value
    return matches.iloc[0]


def _get_healthy_subset(prediction_df, extraction_protocol, control_label=None):
    """Extract the healthy control subset and return target disease labels.

    Args:
        prediction_df: Prediction DataFrame with "Accession_Code" and
            "Disease_Status" columns.
        extraction_protocol: Dict with
            extraction_protocol["disease_status"]["extraction"]["control_value"].
        control_label: Harmonized control label to filter "Disease_Status" on.
            When None, falls back to the raw control value from the protocol.

    Returns:
        Tuple of (accession_code, control_label, healthy_subset, target_labels).
        healthy_subset is the DataFrame filtered to control samples.
        target_labels lists unique non-control disease statuses.
    """
    accession_code = prediction_df["Accession_Code"].unique()[0]
    if control_label is None:
        control_label = _get_raw_control_value(extraction_protocol)
    healthy_subset = prediction_df[prediction_df["Disease_Status"] == control_label]
    target_labels = [x for x in prediction_df["Disease_Status"].unique().tolist() if x != control_label]
    return accession_code, control_label, healthy_subset, target_labels


def get_metadata_dataframe(accession_code: str, artifacts: list[Any]) -> pd.DataFrame:
    """
    Retrieve the metadata DataFrame for a given accession code from a list of artifacts.

    Args:
        accession_code (str): The accession code for which to retrieve the metadata.
        artifacts (List[Any]): A list of artifact references containing metadata.

    Returns:
        pd.DataFrame: The metadata DataFrame.
    """
    metadata_artifact = next((a for a in artifacts if a.kind == "dataset_metadata" and a.accession_code == accession_code), None)
    if metadata_artifact is None:
        raise ValueError("No metadata")
    return pd.read_csv(metadata_artifact.path, index_col=0)


def get_available_methylation_dataframe(accession_code: str, artifacts: list[Any]) -> pd.DataFrame:
    """
    Retrieve the available methylation DataFrame for a given accession code from a list of artifacts.

    Args:
        accession_code (str): The accession code for which to retrieve the methylation data.
        artifacts (List[Any]): A list of artifact references containing methylation data.

    Returns:
        pd.DataFrame: The methylation DataFrame.
    """
    # Check for post-quality control data
    postqc_methylation_data = next((a for a in artifacts if a.kind == "postqc_methylation_data" and a.accession_code == accession_code), None)
    if postqc_methylation_data is not None:
        return read_feather(postqc_methylation_data.path, index_name="subject_id")

    # Check for pre-quality control data
    preqc_methylation_data = next((a for a in artifacts if a.kind == "preqc_methylation_data" and a.accession_code == accession_code), None)
    if preqc_methylation_data is not None:
        return load_metadata_aligned_methylation_data(accession_code, artifacts)

    raise ValueError("No methylation data")


def get_dataset_predictions(accession_code: str, artifacts: list[Any]) -> pd.DataFrame:
    """
    Retrieve the dataset predictions for a given accession code from a list of artifacts.

    Args:
        accession_code (str): The accession code for which to retrieve the dataset predictions.
        artifacts (List[Any]): A list of artifact references containing dataset predictions.

    Returns:
        pd.DataFrame: The dataset predictions DataFrame.
    """
    dataset_predictions_artifact = next((a for a in artifacts if a.kind == "dataset_benchmark" and a.accession_code == accession_code), None)
    if dataset_predictions_artifact is not None:
        return pd.read_csv(dataset_predictions_artifact.path, index_col=0)

    raise ValueError("No dataset predictions")


def compute_age_acceleration(adata: Any, clock_names: Sequence[str]):
    """
    Compute age acceleration for the specified clocks in the given AnnData object.

    Args:
        adata (Any): The AnnData object containing the methylation data.
        clock_names (List[str]): A list of clock names for which to compute age acceleration.

    Returns:
        Any: The AnnData object with age acceleration columns added.
    """
    for clock in clock_names:
        if clock not in adata.obs.columns:
            continue
        # Drop NA for this clock and age
        valid = adata.obs[[clock, "age"]].dropna()
        accel_col = f"{clock}_accel"
        if clock.lower() == "dunedinpace":
            adata.obs.loc[valid.index, accel_col] = adata.obs.loc[valid.index, clock]
            adata.obs[accel_col] = adata.obs[accel_col].astype(float)
            continue
        y = valid[clock]
        X = sm.add_constant(valid["age"])
        model = sm.OLS(y, X).fit()
        residuals = y - model.predict(X)
        # Assign residuals back to the full obs DataFrame
        accel_col = f"{clock}_accel"
        adata.obs[accel_col] = None
        adata.obs.loc[valid.index, accel_col] = residuals
        adata.obs[accel_col] = adata.obs[accel_col].astype(float)
    return adata


def _compute_hc_metric(prediction_df, extraction_protocol, clocks, metric_fn, metric_name, control_label=None):
    """Compute a per-clock metric restricted to healthy control samples.

    Args:
        prediction_df: Prediction DataFrame.
        extraction_protocol: Metadata extraction protocol.
        clocks: List of clock names (or None, which defaults to none).
        metric_fn: Callable(clock_subset, clock_name) -> float.
        metric_name: Column name for the result in the output DataFrame.
        control_label: Harmonized control label to filter "Disease_Status" on.
            When None, falls back to the raw control value from the protocol.

    Returns:
        DataFrame with columns ["Accession_Code", "Clock", metric_name]. Empty
        results keep these columns so downstream merges stay well-formed.
    """
    accession_code, control_label, healthy_subset, _ = _get_healthy_subset(
        prediction_df,
        extraction_protocol,
        control_label=control_label,
    )
    rows = []
    if clocks is None:
        clocks = []
    for clock in clocks:
        if clock.lower() in PACE_CLOCKS:
            continue
        if clock.lower() not in prediction_df.columns:
            continue
        clock_subset = healthy_subset.dropna(subset=[clock.lower(), "age"])
        if len(clock_subset) < 2:
            continue
        score = metric_fn(clock_subset, clock)
        rows.append(
            {
                "Accession_Code": accession_code,
                "Clock": clock,
                metric_name: score,
            }
        )
    return pd.DataFrame(
        {
            "Accession_Code": [row["Accession_Code"] for row in rows],
            "Clock": [row["Clock"] for row in rows],
            metric_name: [row[metric_name] for row in rows],
        }
    )


def compute_mae(
    prediction_df: pd.DataFrame,
    extraction_protocol: dict[str, Any],
    clocks: Sequence[str] | None = None,
    control_label: str | None = None,
) -> pd.DataFrame:
    """Compute the mean absolute error (MAE) between predicted and chronological age for each clock.

    Restricted to healthy control samples. Pace clocks (e.g. DunedinPACE) are
    excluded because their predictions are rates, not ages.

    Args:
        prediction_df: DataFrame with predictions and metadata.
        extraction_protocol: Metadata extraction protocol.
        clocks: Clock names to analyze (uses all columns if None).
        control_label: Harmonized control label to filter "Disease_Status" on.
            When None, falls back to the raw control value from the protocol.

    Returns:
        DataFrame with MAE scores per clock.
    """
    return _compute_hc_metric(
        prediction_df,
        extraction_protocol,
        clocks,
        metric_fn=lambda clock_subset, clock: (abs(clock_subset[clock.lower()] - clock_subset["age"])).mean(),
        metric_name="MAE_score",
        control_label=control_label,
    )


def compute_medae(
    prediction_df: pd.DataFrame,
    extraction_protocol: dict[str, Any],
    clocks: Sequence[str] | None = None,
    control_label: str | None = None,
) -> pd.DataFrame:
    """Compute the median absolute error (MedAE) between predicted and chronological age for each clock.

    Restricted to healthy control samples. Pace clocks (e.g. DunedinPACE) are
    excluded because their predictions are rates, not ages.

    Args:
        prediction_df: DataFrame with predictions and metadata.
        extraction_protocol: Metadata extraction protocol.
        clocks: Clock names to analyze (uses all columns if None).
        control_label: Harmonized control label to filter "Disease_Status" on.
            When None, falls back to the raw control value from the protocol.

    Returns:
        DataFrame with MedAE scores per clock.
    """
    return _compute_hc_metric(
        prediction_df,
        extraction_protocol,
        clocks,
        metric_fn=lambda clock_subset, clock: (abs(clock_subset[clock.lower()] - clock_subset["age"])).median(),
        metric_name="MedAE_score",
        control_label=control_label,
    )


def compute_pearson_r(
    prediction_df: pd.DataFrame,
    extraction_protocol: dict[str, Any],
    clocks: Sequence[str] | None = None,
    control_label: str | None = None,
) -> pd.DataFrame:
    """Compute the Pearson correlation between predicted and chronological age for each clock.

    Restricted to healthy control samples. Pace clocks (e.g. DunedinPACE) are
    excluded for consistency with the error metrics.

    Args:
        prediction_df: DataFrame with predictions and metadata.
        extraction_protocol: Metadata extraction protocol.
        clocks: Clock names to analyze (uses all columns if None).
        control_label: Harmonized control label to filter "Disease_Status" on.
            When None, falls back to the raw control value from the protocol.

    Returns:
        DataFrame with Pearson_R scores per clock.
    """
    return _compute_hc_metric(
        prediction_df,
        extraction_protocol,
        clocks,
        metric_fn=lambda clock_subset, clock: stats.pearsonr(clock_subset[clock.lower()], clock_subset["age"])[0],
        metric_name="Pearson_R_score",
        control_label=control_label,
    )


def _make_pcbrainage_prediction(df, metadata_cols=None, imputer_strategy="knn"):
    """
    Make predictions using the PCBrainAge model.

    Args:
        df (pd.DataFrame): The DataFrame containing the input data.
        metadata_cols (list, optional): A list of metadata columns to exclude from the input data. Defaults to None.
        imputer_strategy (str, optional): The imputation strategy to use. Defaults to 'knn'.

    Returns:
        pd.DataFrame: A DataFrame containing the predictions.
    """
    pcbrainage_model = None
    model_path = os.path.join(str(PROJECT_ROOT), "data", "pcbrainage_model.pkl")
    pcbrainage_model = PCBrainAge.load_state(model_path)
    metadata_cols = metadata_cols or []
    dnam = df[[x for x in df.columns.tolist() if x not in metadata_cols]].copy()
    metadata = df[metadata_cols].copy()
    res = pcbrainage_model.predict(dnam, pheno=metadata, user_imputation=None)
    return res


def _make_corticalage_prediction(df, metadata_cols=None, imputer_strategy="knn"):
    """
    Make predictions using the CorticalAge model.

    Args:
        df (pd.DataFrame): The DataFrame containing the input data.
        metadata_cols (list, optional): A list of metadata columns to exclude from the input data. Defaults to None.
        imputer_strategy (str, optional): The imputation strategy to use. Defaults to 'knn'.

    Returns:
        pd.DataFrame: A DataFrame containing the predictions.
    """
    corticalage_model = None
    model_path = os.path.join(str(PROJECT_ROOT), "data", "corticalage_model.pkl")
    corticalage_model = CorticalAge.load_state(model_path)
    metadata_cols = metadata_cols or []
    dnam = df[[x for x in df.columns.tolist() if x not in metadata_cols]].copy()
    metadata = df[metadata_cols].copy()
    res = corticalage_model.predict(dnam, pheno=metadata, user_imputation=None)
    return res


def make_internal_clock_predictions(df, clocks, metadata_cols=None, imputer_strategy="knn"):
    """
    Make predictions using the specified internal clocks.

    Args:
        df (pd.DataFrame): The DataFrame containing the input data.
        clocks (list): A list of clocks to use for predictions.
        metadata_cols (list, optional): A list of metadata columns to exclude from the input data. Defaults to None.
        imputer_strategy (str, optional): The imputation strategy to use. Defaults to 'knn'.

    Returns:
        pd.DataFrame: A DataFrame containing the predictions.
    """
    results = []
    if "corticalage" in clocks:
        results.append(_make_corticalage_prediction(df, metadata_cols=metadata_cols, imputer_strategy=imputer_strategy))
    if "pcbrainage" in clocks:
        results.append(_make_pcbrainage_prediction(df, metadata_cols=metadata_cols, imputer_strategy=imputer_strategy))
    if len(results) > 1:
        res = reduce(lambda left, right: pd.merge(left, right, on=metadata_cols), results)
    else:
        res = results[0]
    return res
