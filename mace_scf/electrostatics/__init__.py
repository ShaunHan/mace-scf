import sys

from . import electronic_states, fourier_space, hybridization

# loss
from .loss import (
    WeightedLoss,
)

# models
from .localsources import LocalSplitCharges, LocalCharges, FixedChargeBaselinedMACE
from .fixed_point import FixedPoint
from .fixed_point_core import FixedPointCore
from .fixed_point_state import (
    LocalState,
    SCFState,
    FixedPointSCFOptions,
    FixedPointTrainingOptions,
)
from .fixed_point_runner import FixedPointSCFRunner
from .qeq import MACEQEq

# modules of earlier versions, by the names that saved models and scripts know
for _name, _module in (("exchange", electronic_states), ("excitations", electronic_states),
                       ("hubbard", electronic_states), ("fourier_mesh", fourier_space),
                       ("sparse_spectrum", hybridization)):
    sys.modules[f"{__name__}.{_name}"] = _module
