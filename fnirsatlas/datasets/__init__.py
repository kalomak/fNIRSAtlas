"""fnirsatlas datasets."""

from .ajra2026_fnirs_multitask import Ajra2026FnirsMultitask
from .akhter2024_fnirs_grip import Akhter2024FnirsGrip
from .anderson2025_fnirs import Anderson2025FnirsHD, Anderson2025FnirsSparse
from .bak2019_fnirs_tapping import Bak2019FnirsTapping
from .base import BaseFNIRSDataset
from .bids_base import BaseBIDSFNIRSDataset
from .bnci2014_fnirs_ma import Bnci2014FnirsMA
from .bonnal2025_fnirs_me import Bonnal2025FnirsME
from .buccino2016_fnirs_me import Buccino2016FnirsME
from .carlton2026_fnirs_squeezing import Carlton2026FnirsSqueezing
from .cockx2023_fnirs_me import Cockx2023FnirsME
from .feng2026_fnirs_mi import Feng2026FnirsMI
from .ferron2026_fnirs_anesthesia import Ferron2026FnirsAnesthesia
from .gao2023_fnirs_squeezing import Gao2023FnirsSqueezing
from .goldbeck2019_fnirs_rest import Goldbeck2019FnirsRest
from .guerin2023_fnirs_me import Guerin2023FnirsME
from .guevara2024_fnirs_parkinson import Guevara2024FnirsParkinson
from .hefmi2025_fnirs_mi import Hefmi2025FnirsMI
from .herff2014_fnirs_workload import Herff2014FnirsWorkload
from .huang2021_fnirs_workload import Huang2021FnirsWorkload
from .khan2026_fnirs_finger import Khan2026FnirsFinger
from .klein2026_fnirs_motion import Klein2026FnirsMotion
from .klinkhammer2026_fnirs_me import Klinkhammer2026FnirsME
from .lee2019_fnirs_grasp import Lee2019FnirsGrasp
from .lee2022_fnirs_mi import Lee2022FnirsMI
from .lewis2024_fnirs_nback import Lewis2024FnirsNBack, Lewis2024FnirsNBackRest
from .li2020_fnirs_mirror import Li2020FnirsMirror
from .liu2020_fnirs import Liu2020FnirsControl, Liu2020FnirsStroke
from .luhmann2020_fnirs import Luhmann2020FnirsFrontoparietal, Luhmann2020FnirsOccipital
from .luke2021_fnirs_speech import Luke2021FnirsSpeech
from .luke2021_fnirs_tapping import Luke2021FnirsTapping
from .medvedeva2026_fnirs_stroke import Medvedeva2026FnirsStroke
from .mukli2021_fnirs_sleep import Mukli2021FnirsSleep
from .nemo2024_fnirs import Nemo2024FnirsImagery, Nemo2024FnirsPerception
from .ning2024_fnirs_attention import Ning2024FnirsAttention
from .ortega2020_fnirs_grip import Ortega2020FnirsGrip
from .peng2018_fnirs_pain import Peng2018FnirsPain
from .raible2026_fnirs import (
    Raible2026FnirsEmotion,
    Raible2026FnirsME,
    Raible2026FnirsMI,
    Raible2026FnirsMIFQ,
    Raible2026FnirsMusic,
    Raible2026FnirsRest,
    Raible2026FnirsThreat,
)
from .rybar2025_fnirs import Rybar2025FnirsFrontal, Rybar2025FnirsTemporal
from .shadaydeh2025_fnirs_hyperscanning import Shadaydeh2025FnirsHyperscanning
from .shader2021_fnirs_speech import Shader2021FnirsSpeech
from .shin2016_fnirs import Shin2016FnirsMA, Shin2016FnirsMI
from .shin2017_fnirs_ternary import Shin2017FnirsTernary
from .shin2018_fnirs import Shin2018FnirsNBack, Shin2018FnirsWG
from .shin2018_fnirs_ternary import Shin2018FnirsTernary
from .shin2018b_fnirs_ma import Shin2018bFnirsMA
from .yi2025_fnirs_mi import Yi2025FnirsMI
from .yucel2014_fnirs_motion import Yucel2014FnirsMotion
from .yucel2015_fnirs_pain import Yucel2015FnirsPain
from .yucel2025_fnirs import Yucel2025FnirsRest, Yucel2025FnirsSqueezing
from .yucel2025_fnirs_tapping import Yucel2025FnirsTapping
from .zhang2024_fnirs_driving import Zhang2024FnirsDriving

# Datasets paradigms use by default. Other exported datasets load only when named.
BENCHMARK_DATASETS = (
    Akhter2024FnirsGrip,
    Anderson2025FnirsHD,
    Anderson2025FnirsSparse,
    Bak2019FnirsTapping,
    Bnci2014FnirsMA,
    Bonnal2025FnirsME,
    Buccino2016FnirsME,
    Carlton2026FnirsSqueezing,
    Cockx2023FnirsME,
    Gao2023FnirsSqueezing,
    Guevara2024FnirsParkinson,
    Hefmi2025FnirsMI,
    Huang2021FnirsWorkload,
    Khan2026FnirsFinger,
    Klinkhammer2026FnirsME,
    Lee2019FnirsGrasp,
    Lee2022FnirsMI,
    Lewis2024FnirsNBack,
    Lewis2024FnirsNBackRest,
    Li2020FnirsMirror,
    Luke2021FnirsTapping,
    Luke2021FnirsSpeech,
    Yucel2025FnirsTapping,
    Medvedeva2026FnirsStroke,
    Mukli2021FnirsSleep,
    Nemo2024FnirsImagery,
    Nemo2024FnirsPerception,
    Ning2024FnirsAttention,
    Ortega2020FnirsGrip,
    Raible2026FnirsEmotion,
    Raible2026FnirsME,
    Raible2026FnirsMI,
    Raible2026FnirsMIFQ,
    Raible2026FnirsMusic,
    Raible2026FnirsThreat,
    Rybar2025FnirsFrontal,
    Rybar2025FnirsTemporal,
    Shadaydeh2025FnirsHyperscanning,
    Shader2021FnirsSpeech,
    Shin2016FnirsMA,
    Shin2016FnirsMI,
    Shin2018FnirsNBack,
    Shin2018FnirsWG,
    Shin2018bFnirsMA,
    Shin2017FnirsTernary,
    Shin2018FnirsTernary,
    Yi2025FnirsMI,
    Yucel2014FnirsMotion,
    Yucel2015FnirsPain,
    Peng2018FnirsPain,
)


def list_datasets() -> list[str]:
    """Names of all exported fNIRS datasets.

    Returns
    -------
    list of str
        Class names accepted by :func:`get_dataset`.
    """
    bases = (BaseFNIRSDataset, BaseBIDSFNIRSDataset)
    return [
        name
        for name in __all__
        if isinstance(cls := globals()[name], type)
        and issubclass(cls, BaseFNIRSDataset)
        and cls not in bases
    ]


def get_dataset(name: str, **kwargs) -> BaseFNIRSDataset:
    """Instantiate an exported dataset by class name.

    Parameters
    ----------
    name : str
        Dataset class name, e.g. ``"Bnci2014FnirsMA"``. See :func:`list_datasets`.
    **kwargs
        Passed to the dataset constructor.

    Returns
    -------
    BaseFNIRSDataset
        The dataset instance.
    """
    names = list_datasets()
    if name not in names:
        raise ValueError(f"Unknown dataset {name!r}. Available: {', '.join(names)}")
    return globals()[name](**kwargs)


__all__ = [
    "BENCHMARK_DATASETS",
    "Ajra2026FnirsMultitask",
    "Akhter2024FnirsGrip",
    "Anderson2025FnirsHD",
    "Anderson2025FnirsSparse",
    "Bak2019FnirsTapping",
    "BaseBIDSFNIRSDataset",
    "BaseFNIRSDataset",
    "Bnci2014FnirsMA",
    "Bonnal2025FnirsME",
    "Buccino2016FnirsME",
    "Carlton2026FnirsSqueezing",
    "Cockx2023FnirsME",
    "Feng2026FnirsMI",
    "Ferron2026FnirsAnesthesia",
    "Gao2023FnirsSqueezing",
    "Goldbeck2019FnirsRest",
    "Guerin2023FnirsME",
    "Guevara2024FnirsParkinson",
    "Hefmi2025FnirsMI",
    "Herff2014FnirsWorkload",
    "Huang2021FnirsWorkload",
    "Khan2026FnirsFinger",
    "Klein2026FnirsMotion",
    "Klinkhammer2026FnirsME",
    "Lee2019FnirsGrasp",
    "Lee2022FnirsMI",
    "Lewis2024FnirsNBack",
    "Lewis2024FnirsNBackRest",
    "Li2020FnirsMirror",
    "Liu2020FnirsControl",
    "Liu2020FnirsStroke",
    "Luhmann2020FnirsFrontoparietal",
    "Luhmann2020FnirsOccipital",
    "Luke2021FnirsSpeech",
    "Luke2021FnirsTapping",
    "Medvedeva2026FnirsStroke",
    "Mukli2021FnirsSleep",
    "Nemo2024FnirsImagery",
    "Nemo2024FnirsPerception",
    "Ning2024FnirsAttention",
    "Ortega2020FnirsGrip",
    "Peng2018FnirsPain",
    "Raible2026FnirsEmotion",
    "Raible2026FnirsME",
    "Raible2026FnirsMI",
    "Raible2026FnirsMIFQ",
    "Raible2026FnirsMusic",
    "Raible2026FnirsRest",
    "Raible2026FnirsThreat",
    "Rybar2025FnirsFrontal",
    "Rybar2025FnirsTemporal",
    "Shadaydeh2025FnirsHyperscanning",
    "Shader2021FnirsSpeech",
    "Shin2016FnirsMA",
    "Shin2016FnirsMI",
    "Shin2017FnirsTernary",
    "Shin2018FnirsNBack",
    "Shin2018FnirsTernary",
    "Shin2018FnirsWG",
    "Shin2018bFnirsMA",
    "Yi2025FnirsMI",
    "Yucel2014FnirsMotion",
    "Yucel2015FnirsPain",
    "Yucel2025FnirsRest",
    "Yucel2025FnirsSqueezing",
    "Yucel2025FnirsTapping",
    "Zhang2024FnirsDriving",
    "get_dataset",
    "list_datasets",
]
