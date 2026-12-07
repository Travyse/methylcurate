__all__ = [
    "ApprovedLabelMappingSet",
    "ApprovedMapping",
    "BaseMapping",
    "BestGuessMapping",
    "CLMapping",
    "HumanReadableConceptInput",
    "HarmonizationDecisionCacheEntry",
    "HarmonizationReviewDecision",
    "HarmonizationReviewItem",
    "HarmonizationReviewSubmission",
    "LabelMappingSet",
    "MondoMapping",
    "MissingMapping",
    "OntologicalMapping",
    "OntologyCandidate",
    "OntologySearchEntry",
    "PATOMapping",
    "UberonMapping",
    "create_ontology_mapping_model",
]
from typing import Annotated, Literal

from pydantic import BaseModel, Field, create_model, model_validator

HarmonizationConcept = Literal["tissue", "cell_type", "sex", "disease_status"]


class HumanReadableConceptInput(BaseModel):
    """
    Represents a human-readable concept extracted from a dataset's metadata.

    Attributes:
    - dataset_title: A concise title describing the dataset that is being harmonized.
    - dataset_summary: A description of the dataset being harmonized, including any relevant context that may assist in understanding the metadata.
    - dataset_overall_design: A description of the overall design of the dataset, including any relevant context that may
        assist in understanding the metadata.
    - metadata_field_name: The name of the metadata field that this concept was extracted from.
    - metadata_field_key_name: The key name of the metadata field that this concept was extracted from, if applicable.
    - concepts: A list of human readable concepts that were extracted from the metadata for a particular field. Each concept
        includes the original label and any relevant context.
    """

    dataset_title: str = Field(..., description="A concise title describing the dataset that is being harmonized")
    dataset_summary: str | None = Field(
        None,
        description="A description of the dataset being harmonized, including any relevant context that may assist in understanding the metadata.",
    )
    dataset_overall_design: str | None = Field(
        None,
        description=(
            "A description of the overall design of the dataset, including any relevant context that may assist in understanding the metadata."
        ),
    )
    metadata_field_name: str = Field(..., description="The name of the metadata field that this concept was extracted from.")
    metadata_field_key_name: str | None = Field(
        None, description="The key name of the metadata field that this concept was extracted from, if applicable."
    )
    concepts: list[str] = Field(
        ...,
        description=(
            "A list of human readable concepts that were extracted from the metadata for a particular field. Each"
            " concept includes the original label and any relevant context."
        ),
    )


class BaseMapping(BaseModel):
    """
    Represents a base class for all ontology mappings.

    Attributes:
    - ontology_id: The ontology identifier (e.g. MONDO:0004976) of the target label, when known.
    - notes: Additional notes or context about the mapping.
    """

    ontology_id: str | None = Field(
        None,
        description="The ontology identifier (e.g. MONDO:0004976) of the target label, when known.",
    )
    notes: str | None = Field(None, description="Additional notes or context about the mapping")


class MondoMapping(BaseMapping):
    """
    Represents a mapping to the MONDO ontology.

    Attributes:
    - ontology: The ontology being used, in this case "mondo".
    - source_label: The label that is being harmonized to the MONDO ontology.
    - target_label: The ontological label that the source label is being mapped to.
    """

    ontology: Literal["mondo"]
    source_label: str = Field(..., description="The label that is being harmonized to the mondo ontology")
    target_label: str = Field(..., description="The ontological label that the source label is being mapped to")


class UberonMapping(BaseMapping):
    """
    Represents a mapping to the UBERON ontology.

    Attributes:
    - ontology: The ontology being used, in this case "uberon".
    - source_label: The label that is being harmonized to the UBERON ontology.
    - target_label: The ontological label that the source label is being mapped to.
    """

    ontology: Literal["uberon"]
    source_label: str = Field(..., description="The label that is being harmonized to the uberon ontology")
    target_label: str = Field(..., description="The ontological label that the source label is being mapped to")


class CLMapping(BaseMapping):
    """
    Represents a mapping to the CL ontology.

    Attributes:
    - ontology: The ontology being used, in this case "cl".
    - source_label: The label that is being harmonized to the CL ontology.
    - target_label: The ontological label that the source label is being mapped to.
    """

    ontology: Literal["cl"]
    source_label: str = Field(..., description="The label that is being harmonized to the cl ontology")
    target_label: str = Field(..., description="The ontological label that the source label is being mapped to")


class PATOMapping(BaseMapping):
    """
    Represents a mapping to the PATO ontology.

    Attributes:
    - ontology: The ontology being used, in this case "pato".
    - source_label: The label that is being harmonized to the PATO ontology.
    - target_label: The harmonized sex label: "Male", "Female", or "Unknown/Other",
        matching the vocabulary produced by the sex harmonization pipeline.
    """

    ontology: Literal["pato"]
    source_label: str = Field(..., description="The label that is being harmonized to the PATO ontology")
    target_label: Literal["Male", "Female", "Unknown/Other"] = Field(
        ...,
        description=(
            "The harmonized sex label: 'Male', 'Female', or 'Unknown/Other', matching the vocabulary produced by the sex harmonization pipeline."
        ),
    )


class BestGuessMapping(BaseMapping):
    """
    Represents a mapping where the best guess was made for the ontological label.

    Attributes:
    - ontology: The ontology being used, in this case "best_guess".
    - source_label: The label that is being harmonized but failed to map to the ontology, so a best guess was made based
        on the label and context. This field represents the original label.
    - target_label: The best guess ontological label that the source label is being mapped to, based on the label and context.
    """

    ontology: Literal["best_guess"]
    source_label: str = Field(
        ...,
        description=(
            "The label that is being harmonized but failed to map to the ontology, so a best guess was made based on"
            " the label and context. This field represents the original label."
        ),
    )
    target_label: str = Field(
        ...,
        description="The best guess ontological label that the source label is being mapped to, based on the label and context.",
    )


class MissingMapping(BaseMapping):
    """
    Represents a mapping where the source label failed to map to any ontology.

    Attributes:
    - ontology: The ontology being used, in this case "missing".
    - source_label: The label that was meant to be harmonized but failed.
    """

    ontology: Literal["missing"]
    source_label: str = Field(..., description="The label that was meant to be harmonized but failed")
    target_label: None = None


OntologicalMapping = Annotated[
    MondoMapping | UberonMapping | CLMapping | PATOMapping | BestGuessMapping | MissingMapping,
    Field(discriminator="ontology"),
]


class LabelMappingSet(BaseModel):
    """
    Represents a set of label mappings.

    Attributes:
    - mappings: A list of ontological mappings.
    """

    mappings: list[OntologicalMapping]


def create_ontology_mapping_model(
    allowed_source_labels: list[str],
    ontology_literal: str,
    ontology_name: str,
    allowed_target_labels: list[str] | None = None,
    high_level: bool = False,
) -> tuple[BaseModel, BaseModel]:
    """
    Creates a dynamic ontology mapping model based on the provided parameters.

    Parameters:
    - allowed_source_labels: A list of allowed source labels for the mapping.
    - ontology_literal: The literal value representing the ontology.
    - ontology_name: The name of the ontology.
    - allowed_target_labels: An optional list of allowed target labels for the mapping.
    - high_level: A boolean indicating if the mapping is high level.

    Returns:
        A tuple containing the dynamic ontology mapping model and the dynamic label mapping set model.
    """
    if ontology_name == "pato":
        LabelMappingSetDyn = create_model(
            f"LabelMappingSetModel__{ontology_name}__{abs(hash((allowed_source_labels, allowed_target_labels)))}",
            __base__=BaseModel,
            mappings=(
                list[PATOMapping],
                Field(
                    ...,
                    min=len(allowed_source_labels),
                    description=f"This represents the suggested mappings of the labels to the {ontology_name} ontology.",
                ),
            ),
        )
        return PATOMapping, LabelMappingSetDyn  # type: ignore

    allowed_source_labels = tuple(allowed_source_labels)  # type: ignore
    allowed_target_labels = tuple(allowed_target_labels) if allowed_target_labels is not None else None  # type: ignore

    if allowed_target_labels is not None:
        params = {
            "ontology": (
                Literal[ontology_literal],  # type: ignore
                Field(
                    ...,
                    description=f"This represents the ontology that the mapping is using, in this case {ontology_name}",
                ),
            ),
            "source_label": (
                Literal[allowed_source_labels],  # type: ignore
                Field(..., description=f"The input label to harmonize to the `{ontology_name}` ontology."),
            ),
            "target_label": (
                Literal[allowed_target_labels],  # type: ignore
                Field(..., description=f"The `{ontology_name}` ontology label that the source label maps to."),
            ),
            "ontology_id": (
                str | None,
                Field(None, description=f"The `{ontology_name}` ontology identifier of the target label, when known."),
            ),
            "notes": (str | None, Field(None, description="Additional notes or context about the mapping")),
        }
    else:
        target_label_description = (
            f"The high level category to match the source_label to, relevant to the {ontology_name} ontology."
            if high_level
            else f"The `{ontology_name}` ontology label, or something similar, that the source label maps to."
        )
        params = {
            "ontology": (
                Literal[ontology_literal],  # type: ignore
                Field(
                    ...,
                    description=f"This represents the ontology that the mapping is using, in this case {ontology_name}",
                ),
            ),
            "source_label": (
                Literal[allowed_source_labels],  # type: ignore
                Field(..., description=f"The input label to harmonize to the `{ontology_name}` ontology."),
            ),
            "target_label": (str, Field(..., description=target_label_description)),
            "ontology_id": (
                str | None,
                Field(None, description=f"The `{ontology_name}` ontology identifier of the target label, when known."),
            ),
            "notes": (str | None, Field(None, description="Additional notes or context about the mapping")),
        }

    OntologyMappingDyn = create_model(  # type: ignore
        f"OntologyMappingModel__{ontology_literal}__{abs(hash((allowed_source_labels, allowed_target_labels)))}",
        __base__=BaseModel,
        **params,
    )

    OntologicalMappingOrMissingDyn = Annotated[OntologyMappingDyn | MissingMapping, Field(discriminator="ontology")]

    LabelMappingSetDyn = create_model(
        f"LabelMappingSetModel__{ontology_literal}__{abs(hash((allowed_source_labels, allowed_target_labels)))}",
        __base__=BaseModel,
        mappings=(
            list[OntologicalMappingOrMissingDyn],
            Field(
                ...,
                min=len(allowed_source_labels),
                description=f"This represents the suggested mappings of the labels to the {ontology_name} ontology.",
            ),
        ),
    )
    return OntologicalMappingOrMissingDyn, LabelMappingSetDyn  # type: ignore


class OntologyCandidate(BaseModel):
    """
    Represents a candidate ontology term for an interpreted concept.

    Attributes:
    - label: The ontology term label of the candidate.
    - ontology_id: The ontology identifier (obo_id, e.g. MONDO:0004976) of the candidate, when available.
    """

    label: str = Field(..., description="The ontology term label of the candidate.")
    ontology_id: str | None = Field(None, description="The ontology identifier (obo_id, e.g. MONDO:0004976) of the candidate, when available.")


class HarmonizationReviewItem(BaseModel):
    """
    Represents a single proposed harmonization presented for human review.

    Attributes:
    - accession_code: The GEO accession code of the dataset the mapping belongs to.
    - field_name: The native metadata field the raw value was extracted from.
    - source_label: The native raw value found in the dataset.
    - interpreted_concept: The human-readable concept the LLM interpreted from the raw value.
    - standardized_term: The standardized ontology term proposed for the raw value.
    - ontology_id: The ontology identifier of the standardized term, when known.
    - ontology: The ontology the standardized term belongs to, or "best_guess" for LLM fallbacks.
    - match_type: Whether the proposal is an ontology match, an LLM fallback, or missing.
    - reasoning: Brief reasoning for the proposed mapping.
    - candidates: Candidate ontology terms offered as override options.
    """

    accession_code: str = Field(..., description="The GEO accession code of the dataset the mapping belongs to.")
    field_name: str = Field(..., description="The native metadata field the raw value was extracted from.")
    source_label: str = Field(..., description="The native raw value found in the dataset.")
    interpreted_concept: str | None = Field(None, description="The human-readable concept the LLM interpreted from the raw value.")
    standardized_term: str = Field(..., description="The standardized ontology term proposed for the raw value.")
    ontology_id: str | None = Field(None, description="The ontology identifier of the standardized term, when known.")
    ontology: str = Field(..., description="The ontology the standardized term belongs to, or 'best_guess' for LLM fallbacks.")
    match_type: Literal["ontology_match", "llm_fallback", "missing"] = Field(
        ...,
        description="Whether the proposal is an ontology match, an LLM fallback, or missing.",
    )
    reasoning: str | None = Field(None, description="Brief reasoning for the proposed mapping.")
    candidates: list[OntologyCandidate] = Field(default_factory=list, description="Candidate ontology terms offered as override options.")


class HarmonizationReviewDecision(BaseModel):
    """
    Represents a human decision on a single proposed harmonization.

    Attributes:
    - accession_code: The GEO accession code of the dataset the mapping belongs to.
    - source_label: The native raw value the decision applies to.
    - decision: Whether the proposal is approved or overridden.
    - override_term: The replacement standardized term, required when decision is "override".
    - override_ontology_id: The ontology identifier of the replacement term, when known.
    - notes: Optional reviewer notes explaining the decision.
    """

    accession_code: str = Field(..., description="The GEO accession code of the dataset the mapping belongs to.")
    source_label: str = Field(..., description="The native raw value the decision applies to.")
    decision: Literal["approve", "override"] = Field(..., description="Whether the proposal is approved or overridden.")
    override_term: str | None = Field(None, description="The replacement standardized term, required when decision is 'override'.")
    override_ontology_id: str | None = Field(None, description="The ontology identifier of the replacement term, when known.")
    notes: str | None = Field(None, description="Optional reviewer notes explaining the decision.")

    @model_validator(mode="after")
    def validate_override_term(self):
        """Ensure an override decision provides a non-empty replacement term."""
        if self.decision == "override" and (self.override_term is None or not self.override_term.strip()):
            raise ValueError("override_term is required when decision is 'override'")
        return self


class HarmonizationReviewSubmission(BaseModel):
    """
    Represents the full human review submission for a set of proposed harmonizations.

    Attributes:
    - action: The review action, always "submit".
    - decisions: The per-item decisions. Items without an explicit decision default to approved.
    """

    action: Literal["submit"] = Field("submit", description="The review action, always 'submit'.")
    decisions: list[HarmonizationReviewDecision] = Field(
        ...,
        min_length=1,
        description="The per-item decisions. Items without an explicit decision default to approved.",
    )


class ApprovedMapping(BaseModel):
    """
    Represents a single human-reviewed harmonization, ready to enter the curated dataset.

    Attributes:
    - source_label: The native raw value found in the dataset.
    - interpreted_concept: The human-readable concept the LLM interpreted from the raw value.
    - standardized_term: The final standardized term after human review.
    - ontology_id: The ontology identifier of the final standardized term, when known.
    - ontology: The ontology the standardized term belongs to, or "best_guess" for LLM fallbacks.
    - match_type: Whether the original proposal was an ontology match, an LLM fallback, or missing.
    - reasoning: Brief reasoning for the proposed mapping.
    - review_status: Whether the proposal was approved as-is or overridden by the reviewer.
    - reviewer_notes: Optional reviewer notes recorded with the decision.
    """

    source_label: str = Field(..., description="The native raw value found in the dataset.")
    interpreted_concept: str | None = Field(None, description="The human-readable concept the LLM interpreted from the raw value.")
    standardized_term: str = Field(..., description="The final standardized term after human review.")
    ontology_id: str | None = Field(None, description="The ontology identifier of the final standardized term, when known.")
    ontology: str = Field(..., description="The ontology the standardized term belongs to, or 'best_guess' for LLM fallbacks.")
    match_type: Literal["ontology_match", "llm_fallback", "missing"] = Field(
        ...,
        description="Whether the original proposal was an ontology match, an LLM fallback, or missing.",
    )
    reasoning: str | None = Field(None, description="Brief reasoning for the proposed mapping.")
    review_status: Literal["approved", "overridden"] = Field(
        ..., description="Whether the proposal was approved as-is or overridden by the reviewer."
    )
    reviewer_notes: str | None = Field(None, description="Optional reviewer notes recorded with the decision.")


class ApprovedLabelMappingSet(BaseModel):
    """
    Represents the human-reviewed label mapping set for a dataset and concept.

    Attributes:
    - mappings: The approved mappings, one per raw label.
    """

    mappings: list[ApprovedMapping] = Field(..., description="The approved mappings, one per raw label.")


class OntologySearchEntry(BaseModel):
    """
    Represents a single ontology search result entry, as returned by the OLS API.

    Attributes:
    - ontology: The ontology the entry was found in.
    - id: The ontology identifier (obo_id) of the entry, when available.
    - label: The ontology term label of the entry, when available.
    """

    ontology: str | None = Field(None, description="The ontology the entry was found in.")
    id: str | None = Field(None, description="The ontology identifier (obo_id) of the entry, when available.")
    label: str | None = Field(None, description="The ontology term label of the entry, when available.")


class HarmonizationDecisionCacheEntry(BaseModel):
    """
    Represents a cached, human-reviewed harmonization pipeline snapshot, scoped to a model.

    The cache entry records the exact reviewed outputs (guesses, ontology selections,
    candidates) and the human decisions that approved or overrode them, keyed by the
    model/provider that produced the proposals and the identity of the underlying data.

    Attributes:
    - model: The LLM model name the proposals were produced with.
    - provider: The LLM provider the proposals were produced with.
    - accession_code: The GEO accession code of the dataset.
    - concept: The harmonized concept (e.g. "disease", "tissue", "cell_type", "sex").
    - field_name: The native metadata field the raw values were extracted from.
    - labels_sha256: A sha256 over the accession, concept, field name, and sorted raw labels.
    - created_at: The ISO8601 timestamp when the entry was written.
    - origin_run_id: The run id of the run that produced the entry, when known.
    - guessed: The human-readable label guesses (null for sex).
    - selection: The ontology label selections, with ontology identifiers attached.
    - candidates: The OLS candidate terms per interpreted concept, for override options.
    - approved: The approved mapping set produced by the review.
    - decisions: The human decisions submitted for the review.
    """

    model: str = Field(..., description="The LLM model name the proposals were produced with.")
    provider: str = Field(..., description="The LLM provider the proposals were produced with.")
    accession_code: str = Field(..., description="The GEO accession code of the dataset.")
    concept: str = Field(..., description="The harmonized concept (e.g. 'disease', 'tissue', 'cell_type', 'sex').")
    field_name: str = Field(..., description="The native metadata field the raw values were extracted from.")
    labels_sha256: str = Field(..., description="A sha256 over the accession, concept, field name, and sorted raw labels.")
    created_at: str = Field(..., description="The ISO8601 timestamp when the entry was written.")
    origin_run_id: str | None = Field(None, description="The run id of the run that produced the entry, when known.")
    guessed: LabelMappingSet | None = Field(None, description="The human-readable label guesses (null for sex).")
    selection: LabelMappingSet = Field(..., description="The ontology label selections, with ontology identifiers attached.")
    candidates: dict[str, list[OntologySearchEntry]] = Field(
        default_factory=dict, description="The OLS candidate terms per interpreted concept, for override options."
    )
    approved: ApprovedLabelMappingSet = Field(..., description="The approved mapping set produced by the review.")
    decisions: list[HarmonizationReviewDecision] = Field(default_factory=list, description="The human decisions submitted for the review.")
