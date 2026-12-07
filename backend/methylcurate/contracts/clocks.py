__all__ = [
    "CLOCK_CATALOG",
    "METHYLATION_CLOCK_NAMES",
    "ClockCatalogEntry",
    "ClockSelectionField",
    "ClockSelectionSubmission",
    "MethylationAgingClock",
    "build_clock_selection_fields",
]

from collections.abc import Sequence
from typing import Literal, cast, get_args

from pydantic import BaseModel, Field, model_validator

# Call pyaging here to get the clock names. Filter by metadata for humans and methylation. Then remove any mention of CpGPT

MethylationClocks = Literal[
    "altumage",
    "dunedinpace",
    "dnamic",
    "dnamphenoage",
    "grimage",
    "grimage2",
    "horvath2013",
    "hannum",
    "intrinclock",
    "pcgrimage",
    "pchannum",
    "pchorvath2013",
    "pcphenoage",
    "pcskinandblood",
    "skinandblood",
    "systemsage",
    "systemsageblood",
    "corticalage",
    "pcbrainage",
    "systemsagebrain",
    "systemsageheart",
    "systemsagehormone",
    "systemsageimmune",
    "systemsageinflammation",
    "systemsagekidney",
    "systemsageliver",
    "systemsagelung",
    "systemsagemetabolic",
    "systemsagemusculoskeletal",
    "zhangblup",
    "zhangen",
    "zhangmortality",
]

METHYLATION_CLOCK_NAMES: tuple[MethylationClocks, ...] = cast(
    "tuple[MethylationClocks, ...]",
    get_args(MethylationClocks),
)


class MethylationAgingClock(BaseModel):
    """
    Model representing a methylation aging clock, including its name and any relevant metadata.

    Attributes:
        clock_name (MethylationClocks): The name of the methylation aging clock.
    """

    clock_name: MethylationClocks


class ClockCatalogEntry(BaseModel):
    """
    Human-readable metadata for one supported methylation aging clock.

    Attributes:
        name (MethylationClocks): The canonical clock name used by pyaging and the API.
        label: A short human-readable display name for the clock.
        description: A brief explanation of what the clock measures.
    """

    name: MethylationClocks
    label: str
    description: str


CLOCK_CATALOG: dict[str, ClockCatalogEntry] = {
    entry.name: entry
    for entry in [
        ClockCatalogEntry(name="altumage", label="AltumAge", description="Deep-learning based epigenetic aging clock."),
        ClockCatalogEntry(name="dunedinpace", label="DunedinPACE", description="Pace of aging: estimated biological age change per year."),
        ClockCatalogEntry(name="dnamic", label="DNAm Intrinsic Clock", description="Intrinsic-epigenetic aging clock."),
        ClockCatalogEntry(name="dnamphenoage", label="DNAm PhenoAge", description="Phenotypic age epigenetic clock (Levine et al. 2018)."),
        ClockCatalogEntry(name="grimage", label="GrimAge", description="Plasma-protein-based mortality prediction clock (Lu et al. 2019)."),
        ClockCatalogEntry(name="grimage2", label="GrimAgeV2", description="Updated GrimAge mortality prediction clock (Lu et al. 2022)."),
        ClockCatalogEntry(name="horvath2013", label="Horvath 2013", description="Pan-tissue multi-sample epigenetic clock."),
        ClockCatalogEntry(name="hannum", label="Hannum", description="Blood-based epigenetic aging clock (Hannum et al. 2012)."),
        ClockCatalogEntry(name="intrinclock", label="Intrinsic Clock", description="Cell-composition-adjusted intrinsic epigenetic clock."),
        ClockCatalogEntry(name="pcgrimage", label="PC-GrimAge", description="Principal-component version of GrimAge."),
        ClockCatalogEntry(name="pchannum", label="PC-Hannum", description="Principal-component version of the Hannum clock."),
        ClockCatalogEntry(name="pchorvath2013", label="PC-Horvath", description="Principal-component version of the Horvath 2013 clock."),
        ClockCatalogEntry(name="pcphenoage", label="PC-PhenoAge", description="Principal-component version of DNAm PhenoAge."),
        ClockCatalogEntry(name="pcskinandblood", label="PC-SkinAndBlood", description="Principal-component version of the Skin & Blood clock."),
        ClockCatalogEntry(name="skinandblood", label="Skin & Blood", description="Skin and blood epigenetic aging clock (Horvath et al. 2018)."),
        ClockCatalogEntry(name="systemsage", label="SystemAge", description="Composite systems aging clock."),
        ClockCatalogEntry(name="systemsageblood", label="SystemAge (Blood)", description="Organ-specific aging clock for blood."),
        ClockCatalogEntry(name="corticalage", label="CorticalAge", description="Brain cortical epigenetic aging clock."),
        ClockCatalogEntry(name="pcbrainage", label="PCBrainAge", description="Principal-component based brain age clock."),
        ClockCatalogEntry(name="systemsagebrain", label="SystemAge (Brain)", description="Organ-specific aging clock for brain."),
        ClockCatalogEntry(name="systemsageheart", label="SystemAge (Heart)", description="Organ-specific aging clock for heart."),
        ClockCatalogEntry(name="systemsagehormone", label="SystemAge (Hormone)", description="Organ-specific aging clock for the hormone system."),
        ClockCatalogEntry(name="systemsageimmune", label="SystemAge (Immune)", description="Organ-specific aging clock for the immune system."),
        ClockCatalogEntry(
            name="systemsageinflammation", label="SystemAge (Inflammation)", description="Organ-specific aging clock for inflammation."
        ),
        ClockCatalogEntry(name="systemsagekidney", label="SystemAge (Kidney)", description="Organ-specific aging clock for kidney."),
        ClockCatalogEntry(name="systemsageliver", label="SystemAge (Liver)", description="Organ-specific aging clock for liver."),
        ClockCatalogEntry(name="systemsagelung", label="SystemAge (Lung)", description="Organ-specific aging clock for lung."),
        ClockCatalogEntry(
            name="systemsagemetabolic", label="SystemAge (Metabolic)", description="Organ-specific aging clock for the metabolic system."
        ),
        ClockCatalogEntry(
            name="systemsagemusculoskeletal",
            label="SystemAge (Musculoskeletal)",
            description="Organ-specific aging clock for the musculoskeletal system.",
        ),
        ClockCatalogEntry(name="zhangblup", label="Zhang BLUP", description="Best linear unbiased prediction mortality clock (Zhang et al. 2017)."),
        ClockCatalogEntry(name="zhangen", label="Zhang EN", description="Elastic net epigenetic aging clock (Zhang et al. 2017)."),
        ClockCatalogEntry(name="zhangmortality", label="Zhang Mortality", description="Mortality risk score clock (Zhang et al. 2017)."),
    ]
}


class ClockSelectionField(BaseModel):
    """
    One selectable clock checkbox rendered on the clock selection card.

    Attributes:
        id (MethylationClocks): The canonical clock name.
        label: A short human-readable display name for the clock.
        description: A brief explanation of what the clock measures.
        checked: Whether the clock is pre-checked on the card.
    """

    id: MethylationClocks
    label: str
    description: str
    checked: bool = False


class ClockSelectionSubmission(BaseModel):
    """
    The validated human submission for the clock selection review.

    Attributes:
        action: The review action, always "submit".
        clocks: The selected clock names. At least one clock must be selected and
            duplicates are not allowed.
    """

    action: Literal["submit"] = "submit"
    clocks: list[MethylationClocks] = Field(..., min_length=1, description="Selected clocks to benchmark, at least one required")

    @model_validator(mode="after")
    def validate_no_duplicates(self):
        """Ensure the selected clock list contains no duplicates."""
        if len(set(self.clocks)) != len(self.clocks):
            raise ValueError("clocks must not contain duplicates")
        return self


def build_clock_selection_fields(preselected: Sequence[str] | None = None) -> list[ClockSelectionField]:
    """
    Build the clock selection card fields, one per supported clock in catalog order.

    Args:
        preselected: Clock names to pre-check on the card (e.g. those the user named
            in the request). Unknown names are ignored.

    Returns:
        One ClockSelectionField per supported clock, in canonical catalog order.
    """
    preselected_set = {str(clock).lower() for clock in (preselected or [])}
    return [
        ClockSelectionField(
            id=name,
            label=CLOCK_CATALOG[name].label,
            description=CLOCK_CATALOG[name].description,
            checked=name in preselected_set,
        )
        for name in METHYLATION_CLOCK_NAMES
    ]
