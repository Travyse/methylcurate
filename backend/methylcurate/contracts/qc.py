__all__ = [
    "CpGLevelQCInput",
    "CpGLevelQCResult",
    "DNAmQCInput",
    "DNAmQCResult",
    "ImputationInput",
    "InterarrayCorrelationQCInput",
    "InterarrayCorrelationQCResult",
    "KNNImputerModelInput",
    "PreprocessClippingInput",
    "PreprocessDataInput",
    "PreprocessDataResult",
    "QC_REVIEW_FIELD_SPECS",
    "QC_REVIEW_FIELD_SPEC_BY_KEY",
    "QCReviewField",
    "QCReviewFieldKey",
    "QCReviewFieldSpec",
    "QCReviewSubmission",
    "QCReviewValue",
    "QcConfig",
    "SampleLevelQCInput",
    "SampleLevelQCResult",
    "SimpleImputerModelInput",
    "build_qc_review_fields",
]

import os
import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from ..utils.helper import NonEmptyStr

# ----------------------------
# Data-Type Conversion
# ----------------------------


class PreprocessClippingInput(BaseModel):
    """
    Represents the input for clipping during preprocessing.

    Attributes:
        - lower_bound: The lower bound for clipping (inclusive).
        - upper_bound: The upper bound for clipping (inclusive).
    """

    lower_bound: float | None = Field(ge=0.0, le=1.0, description="Lower bound for clipping (inclusive)")
    upper_bound: float | None = Field(ge=0.0, le=1.0, description="Upper bound for clipping (inclusive)")


class PreprocessDataInput(BaseModel):
    """
    Represents the input for data preprocessing.

    Attributes:
        - from_type: The current data type of the input data.
        - to_type: The desired data type to convert to.
        - clipping: Choice to apply clipping before conversion.
    """

    from_type: Literal["beta", "m"] | None = Field(None, description="The current data type of the input data")
    to_type: Literal["beta", "m"] = Field(..., description="The desired data type to convert to")
    clipping: PreprocessClippingInput | None = Field(None, description="Choice to apply clipping before conversion")


class PreprocessDataResult(BaseModel):
    """
    Represents the result of data preprocessing.

    Attributes:
        - data_type: The data type of the processed data.
    """

    data_type: Literal["beta", "m"]


# ----------------------------
# QC
# ----------------------------


class SampleLevelQCInput(BaseModel):
    """
    Represents the input for sample-level quality control (QC).

    Attributes:
        - missing_cutoff: The maximum allowed fraction of missing values per sample.
    """

    missing_cutoff: float = Field(0.1, ge=0.0, le=1.0, description="Maximum allowed fraction of missing values per sample")


class SampleLevelQCResult(BaseModel):
    """
    Represents the result of sample-level quality control (QC).

    Attributes:
        - removed_samples: List of sample IDs removed during QC.
    """

    removed_samples: list[NonEmptyStr] = Field(default_factory=list, description="List of sample IDs removed during QC")


class SimpleImputerModelInput(BaseModel):
    """
    Represents the input for a simple imputer model.

    Attributes:
        - concept: The concept of the imputer model, in this case "simple".
        - strategy: The imputation strategy to use.
    """

    concept: Literal["simple"] = "simple"
    strategy: Literal["mean", "median", "most_frequent", "constant"] = Field("mean", description="Imputation strategy to use")


class KNNImputerModelInput(BaseModel):
    """
    Represents the input for a KNN imputer model.

    Attributes:
        - concept: The concept of the imputer model, in this case "knn".
        - n_neighbors: The number of neighbors to use for KNN imputation.
        - weights: The weighting strategy for KNN imputation.
    """

    concept: Literal["knn"] = "knn"
    n_neighbors: int = Field(5, ge=1, description="Number of neighbors to use for KNN imputation")
    weights: Literal["uniform", "distance"] = Field("uniform", description="Weighting strategy for KNN imputation")


ImputerModelInput = SimpleImputerModelInput | KNNImputerModelInput


class ImputationInput(BaseModel):
    """
    Represents the input for an imputation strategy.

    Attributes:
        - strategy: The imputation strategy to use.
        - stratify_by: The column name to stratify by if strategy is 'stratify'.
        - imputation_model: The imputer model to use for handling missing values.
    """

    strategy: Literal["stratify", "whole"] = Field("whole", description="Imputation strategy to use")
    stratify_by: NonEmptyStr | None = Field(None, description="Column name to stratify by if strategy is 'stratify'")
    imputation_model: ImputerModelInput = Field(
        default_factory=lambda: SimpleImputerModelInput(),
        description="Imputer model to use for handling missing values",
    )


class CpGLevelQCInput(BaseModel):
    """
    Represents the input for CpG-level quality control (QC).

    Attributes:
        - missing_cutoff: The maximum allowed fraction of missing values per CpG site.
        - imputation_strategy: The imputation strategy for handling missing CpG values.
    """

    missing_cutoff: float = Field(0.2, ge=0.0, le=1.0, description="Maximum allowed fraction of missing values per CpG site")
    imputation_strategy: ImputationInput = Field(
        default_factory=lambda: ImputationInput(strategy="whole"),
        description="Imputation strategy for handling missing CpG values",
    )


class CpGLevelQCResult(BaseModel):
    """
    Represents the result of CpG-level quality control (QC).

    Attributes:
        - removed_cpgs: List of CpG IDs removed during QC.
        - missing_before_imputation: Fraction of missing values before imputation.
    """

    removed_cpgs: list[NonEmptyStr] = Field(default_factory=list, description="List of CpG IDs removed during QC")
    missing_before_imputation: float = Field(0.0, ge=0.0, le=1.0, description="Fraction of missing values before imputation")


class DNAmQCInput(BaseModel):
    """
    Represents the input for DNA methylation (DNAm) quality control (QC).

    Attributes:
        - dnam_cutoff: The minimum allowed DNAm value per sample.
    """

    dnam_cutoff: float = Field(0.96, ge=0.0, le=1.0, description="Minimum allowed DNAm value per sample")


class DNAmQCResult(BaseModel):
    """
    Represents the result of DNA methylation (DNAm) quality control (QC).

    Attributes:
        - removed_samples: List of sample IDs removed during DNAm QC.
    """

    removed_samples: list[NonEmptyStr] = Field(default_factory=list, description="List of sample IDs removed during DNAm QC")


class InterarrayCorrelationQCInput(BaseModel):
    """
    Represents the input for inter-array correlation quality control (QC).

    Attributes:
        - correlation_cutoff: The minimum allowed mean inter-array correlation per sample.
    """

    correlation_cutoff: float = Field(0.9, ge=0.0, le=1.0, description="Minimum allowed mean inter-array correlation per sample")


class InterarrayCorrelationQCResult(BaseModel):
    """
    Represents the result of inter-array correlation quality control (QC).

    Attributes:
        - removed_samples: List of sample IDs removed during inter-array correlation QC.
    """

    removed_samples: list[NonEmptyStr] = Field(default_factory=list, description="List of sample IDs removed during inter-array correlation QC")
    notes: str | None = Field(default=None, description="Optional notes about the QC process")


# ----------------------------
# QC Configuration File
# ----------------------------


class QcConfig(BaseModel):
    dnam_cutoff: float | None = Field(None, ge=0.0, le=1.0, description="Minimum allowed DNAm value per sample")
    sample_level_missing_cutoff: float | None = Field(None, ge=0.0, le=1.0, description="Max allowed fraction of missing values per sample")
    cpg_level_missing_cutoff: float | None = Field(None, ge=0.0, le=1.0, description="Max allowed fraction of missing values per CpG site")
    correlation_cutoff: float | None = Field(None, ge=0.0, le=1.0, description="Min allowed mean inter-array correlation per sample")

    @staticmethod
    def _interpolate_env(value: str) -> str:
        pattern = re.compile(r"\$\{(\w+)\}")
        missing: list[str] = []

        def _replace(match: re.Match[str]) -> str:
            var = match.group(1)
            val = os.getenv(var)
            if val is None:
                missing.append(var)
                return match.group(0)
            return val

        result = pattern.sub(_replace, value)
        if missing:
            raise ValueError(f"Environment variable(s) not set: {', '.join(missing)}")
        return result

    @classmethod
    def _interpolate_value(cls, value):
        if isinstance(value, str):
            return cls._interpolate_env(value)
        if isinstance(value, list):
            return [cls._interpolate_value(v) for v in value]
        if isinstance(value, dict):
            return {k: cls._interpolate_value(v) for k, v in value.items()}
        return value

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QcConfig | None":
        resolved = os.path.expandvars(str(path))
        resolved = os.path.expanduser(resolved)

        if not os.path.isfile(resolved):
            return None

        try:
            import yaml
        except ImportError as err:
            raise ImportError("pyyaml is required to load QC config from a YAML file. Install it with: pip install pyyaml>=6.0") from err

        with open(resolved) as f:
            raw = yaml.safe_load(f)

        if raw is None:
            return cls()

        if not isinstance(raw, dict):
            raise ValueError(f"QC config file must contain a YAML mapping, got: {type(raw).__name__}")

        known_fields = {"dnam_cutoff", "sample_level_missing_cutoff", "cpg_level_missing_cutoff", "correlation_cutoff"}
        interpolated = {k: cls._interpolate_value(v) for k, v in raw.items() if k in known_fields}

        return cls(**interpolated)


# ----------------------------
# QC Parameter Review (HITL)
# ----------------------------

QCReviewFieldKey = Literal[
    "dnam_cutoff",
    "sample_level_missing_cutoff",
    "cpg_level_missing_cutoff",
    "correlation_cutoff",
]


class QCReviewFieldSpec(BaseModel):
    """
    Static definition of one reviewable QC parameter field.

    Attributes:
        - key: The parameter key, matching the qc_config.yml field names.
        - label: Human-readable short label shown on the review card.
        - description: Explanation of what the parameter controls.
        - min: Minimum allowed value (inclusive).
        - max: Maximum allowed value (inclusive).
        - step: Suggested increment for numeric inputs.
    """

    key: QCReviewFieldKey
    label: NonEmptyStr
    description: str
    min: float
    max: float
    step: float


QC_REVIEW_FIELD_SPECS: tuple[QCReviewFieldSpec, ...] = (
    QCReviewFieldSpec(
        key="dnam_cutoff",
        label="Minimum DNAm value",
        description="Minimum allowed DNAm value per sample. Samples with maximum DNAm below this value are removed.",
        min=0.0,
        max=1.0,
        step=0.01,
    ),
    QCReviewFieldSpec(
        key="sample_level_missing_cutoff",
        label="Sample-level missingness cutoff",
        description="Maximum allowed fraction of missing values per sample. Samples exceeding this are removed.",
        min=0.0,
        max=1.0,
        step=0.01,
    ),
    QCReviewFieldSpec(
        key="cpg_level_missing_cutoff",
        label="CpG-level missingness cutoff",
        description="Maximum allowed fraction of missing values per CpG site. CpG sites exceeding this are removed before imputation.",
        min=0.0,
        max=1.0,
        step=0.01,
    ),
    QCReviewFieldSpec(
        key="correlation_cutoff",
        label="Inter-array correlation cutoff",
        description="Minimum allowed mean inter-array correlation per sample. Samples below this threshold are removed.",
        min=0.0,
        max=1.0,
        step=0.01,
    ),
)

QC_REVIEW_FIELD_SPEC_BY_KEY: dict[str, QCReviewFieldSpec] = {spec.key: spec for spec in QC_REVIEW_FIELD_SPECS}


class QCReviewField(BaseModel):
    """
    One typed parameter field rendered on the QC review card.

    Attributes:
        - key: The parameter key, matching the qc_config.yml field names.
        - label: Human-readable short label shown on the review card.
        - description: Explanation of what the parameter controls.
        - value: The default value pre-filled from the QC configuration.
        - min: Minimum allowed value (inclusive).
        - max: Maximum allowed value (inclusive).
        - step: Suggested increment for numeric inputs.
    """

    key: QCReviewFieldKey
    label: NonEmptyStr
    description: str
    value: float
    min: float
    max: float
    step: float | None = None

    @model_validator(mode="after")
    def validate_value_in_bounds(self):
        """Ensure the pre-filled value lies within the field's bounds."""
        if not (self.min <= self.value <= self.max):
            raise ValueError(f"value for {self.key} must be between {self.min} and {self.max}")
        return self


class QCReviewValue(BaseModel):
    """
    One submitted QC parameter value from the human review.

    Attributes:
        - key: The parameter key the value applies to.
        - value: The submitted value, enforced against the field's bounds.
    """

    key: QCReviewFieldKey
    value: float

    @model_validator(mode="after")
    def validate_value_in_bounds(self):
        """Ensure the submitted value lies within the field spec's bounds."""
        spec = QC_REVIEW_FIELD_SPEC_BY_KEY[self.key]
        if not (spec.min <= self.value <= spec.max):
            raise ValueError(f"value for {self.key} must be between {spec.min} and {spec.max}")
        return self


class QCReviewSubmission(BaseModel):
    """
    The validated human submission for the QC parameter review.

    Attributes:
        - action: The review action, always "submit".
        - values: One value per QC parameter field, each bounds-checked.
    """

    action: Literal["submit"] = "submit"
    values: list[QCReviewValue] = Field(..., description="Submitted values for each QC parameter")

    @model_validator(mode="after")
    def validate_one_value_per_field(self):
        """Ensure exactly one value is submitted for each QC parameter field."""
        expected = {spec.key for spec in QC_REVIEW_FIELD_SPECS}
        keys = [value.key for value in self.values]
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError(f"must submit exactly one value for each QC parameter: {sorted(expected)}")
        return self


def build_qc_review_fields(
    *,
    dnam_cutoff: float,
    sample_level_missing_cutoff: float,
    cpg_level_missing_cutoff: float,
    correlation_cutoff: float,
) -> list[QCReviewField]:
    """
    Build the review card fields with the given default values.

    Args:
        dnam_cutoff: Default minimum allowed DNAm value per sample.
        sample_level_missing_cutoff: Default maximum missing fraction per sample.
        cpg_level_missing_cutoff: Default maximum missing fraction per CpG site.
        correlation_cutoff: Default minimum mean inter-array correlation per sample.

    Returns:
        One QCReviewField per QC parameter spec, in spec order.
    """
    defaults = {
        "dnam_cutoff": dnam_cutoff,
        "sample_level_missing_cutoff": sample_level_missing_cutoff,
        "cpg_level_missing_cutoff": cpg_level_missing_cutoff,
        "correlation_cutoff": correlation_cutoff,
    }
    return [QCReviewField(**spec.model_dump(), value=defaults[spec.key]) for spec in QC_REVIEW_FIELD_SPECS]
