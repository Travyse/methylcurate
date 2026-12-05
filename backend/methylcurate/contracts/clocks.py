__all__ = []

from typing import Literal

from pydantic import BaseModel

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


class MethylationAgingClock(BaseModel):
    """
    Model representing a methylation aging clock, including its name and any relevant metadata.

    Attributes:
        clock_name (MethylationClocks): The name of the methylation aging clock.
    """

    clock_name: MethylationClocks
