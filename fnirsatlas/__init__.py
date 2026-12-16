"""fnirsatlas - fNIRS extensions for MOABB."""

__version__ = "2.0.0a2"
from .benchmark import aggregate_seed_results, fnirs_benchmark
from .datasets import get_dataset, list_datasets
from .datasets.ajra2026_fnirs_multitask import Ajra2026FnirsMultitask
from .datasets.akhter2024_fnirs_grip import Akhter2024FnirsGrip
from .datasets.anderson2025_fnirs import Anderson2025FnirsHD, Anderson2025FnirsSparse
from .datasets.bak2019_fnirs_tapping import Bak2019FnirsTapping
from .datasets.bnci2014_fnirs_ma import Bnci2014FnirsMA
from .datasets.bonnal2025_fnirs_me import Bonnal2025FnirsME
from .datasets.buccino2016_fnirs_me import Buccino2016FnirsME
from .datasets.carlton2026_fnirs_squeezing import Carlton2026FnirsSqueezing
from .datasets.cockx2023_fnirs_me import Cockx2023FnirsME
from .datasets.feng2026_fnirs_mi import Feng2026FnirsMI
from .datasets.ferron2026_fnirs_anesthesia import Ferron2026FnirsAnesthesia
from .datasets.gao2023_fnirs_squeezing import Gao2023FnirsSqueezing
from .datasets.goldbeck2019_fnirs_rest import Goldbeck2019FnirsRest
from .datasets.guerin2023_fnirs_me import Guerin2023FnirsME
from .datasets.guevara2024_fnirs_parkinson import Guevara2024FnirsParkinson
from .datasets.hefmi2025_fnirs_mi import Hefmi2025FnirsMI
from .datasets.herff2014_fnirs_workload import Herff2014FnirsWorkload
from .datasets.huang2021_fnirs_workload import Huang2021FnirsWorkload
from .datasets.khan2026_fnirs_finger import Khan2026FnirsFinger
from .datasets.klein2026_fnirs_motion import Klein2026FnirsMotion
from .datasets.klinkhammer2026_fnirs_me import Klinkhammer2026FnirsME
from .datasets.lee2019_fnirs_grasp import Lee2019FnirsGrasp
from .datasets.lee2022_fnirs_mi import Lee2022FnirsMI
from .datasets.lewis2024_fnirs_nback import Lewis2024FnirsNBack, Lewis2024FnirsNBackRest
from .datasets.li2020_fnirs_mirror import Li2020FnirsMirror
from .datasets.liu2020_fnirs import Liu2020FnirsControl, Liu2020FnirsStroke
from .datasets.luhmann2020_fnirs import (
    Luhmann2020FnirsFrontoparietal,
    Luhmann2020FnirsOccipital,
)
from .datasets.luke2021_fnirs_speech import Luke2021FnirsSpeech
from .datasets.luke2021_fnirs_tapping import Luke2021FnirsTapping
from .datasets.medvedeva2026_fnirs_stroke import Medvedeva2026FnirsStroke
from .datasets.mukli2021_fnirs_sleep import Mukli2021FnirsSleep
from .datasets.nemo2024_fnirs import Nemo2024FnirsImagery, Nemo2024FnirsPerception
from .datasets.ning2024_fnirs_attention import Ning2024FnirsAttention
from .datasets.ortega2020_fnirs_grip import Ortega2020FnirsGrip
from .datasets.peng2018_fnirs_pain import Peng2018FnirsPain
from .datasets.raible2026_fnirs import (
    Raible2026FnirsEmotion,
    Raible2026FnirsME,
    Raible2026FnirsMI,
    Raible2026FnirsMIFQ,
    Raible2026FnirsMusic,
    Raible2026FnirsRest,
    Raible2026FnirsThreat,
)
from .datasets.rybar2025_fnirs import Rybar2025FnirsFrontal, Rybar2025FnirsTemporal
from .datasets.shadaydeh2025_fnirs_hyperscanning import Shadaydeh2025FnirsHyperscanning
from .datasets.shader2021_fnirs_speech import Shader2021FnirsSpeech
from .datasets.shin2016_fnirs import Shin2016FnirsMA, Shin2016FnirsMI
from .datasets.shin2017_fnirs_ternary import Shin2017FnirsTernary
from .datasets.shin2018_fnirs import Shin2018FnirsNBack, Shin2018FnirsWG
from .datasets.shin2018_fnirs_ternary import Shin2018FnirsTernary
from .datasets.shin2018b_fnirs_ma import Shin2018bFnirsMA
from .datasets.yi2025_fnirs_mi import Yi2025FnirsMI
from .datasets.yucel2014_fnirs_motion import Yucel2014FnirsMotion
from .datasets.yucel2015_fnirs_pain import Yucel2015FnirsPain
from .datasets.yucel2025_fnirs import Yucel2025FnirsRest, Yucel2025FnirsSqueezing
from .datasets.yucel2025_fnirs_tapping import Yucel2025FnirsTapping
from .datasets.zhang2024_fnirs_driving import Zhang2024FnirsDriving
from .evaluations import (
    CrossSessionEvaluation,
    CrossSubjectEvaluation,
    WithinSessionEvaluation,
)
from .paradigms.fnirs import (
    BaseFNIRS,
    Emotion,
    FingerTapping,
    FNIRSClassification,
    MentalArithmetic,
    MotorExecution,
    MotorImagery,
    NBack,
)
from .pipelines.transformations import (
    ChannelMerger,
    ChannelSplitter,
    StandardScalerND,
    TimeCropper,
    UnsqueezeLayer,
    WindowedFeatureExtractor,
)

__all__ = [
    "Ajra2026FnirsMultitask",
    "Akhter2024FnirsGrip",
    "Anderson2025FnirsHD",
    "Anderson2025FnirsSparse",
    "Bak2019FnirsTapping",
    "BaseFNIRS",
    "Bnci2014FnirsMA",
    "Bonnal2025FnirsME",
    "Buccino2016FnirsME",
    "Carlton2026FnirsSqueezing",
    "ChannelMerger",
    "ChannelSplitter",
    "Cockx2023FnirsME",
    "CrossSessionEvaluation",
    "CrossSubjectEvaluation",
    "Emotion",
    "FNIRSClassification",
    "Feng2026FnirsMI",
    "Ferron2026FnirsAnesthesia",
    "FingerTapping",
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
    "MentalArithmetic",
    "MotorExecution",
    "MotorImagery",
    "Mukli2021FnirsSleep",
    "NBack",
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
    "StandardScalerND",
    "TimeCropper",
    "UnsqueezeLayer",
    "WindowedFeatureExtractor",
    "WithinSessionEvaluation",
    "Yi2025FnirsMI",
    "Yucel2014FnirsMotion",
    "Yucel2015FnirsPain",
    "Yucel2025FnirsRest",
    "Yucel2025FnirsSqueezing",
    "Yucel2025FnirsTapping",
    "Zhang2024FnirsDriving",
    "aggregate_seed_results",
    "fnirs_benchmark",
    "get_dataset",
    "list_datasets",
]
