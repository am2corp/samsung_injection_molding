# %% ----------------------------------------
import sys as _sys
import typing as _tp

_parent_dir = "/".join(__file__.split("/")[:-3])
_sys.path.append(f"{_parent_dir}/samsung_release")
# %% ----------------------------------------
from injection_simulation.src.ij_types import *
# %% ----------------------------------------
from injection_simulation.src.data.dataset import BatchData
# %% ----------------------------------------
class PredFn(_tp.Protocol):
    def __call__(
        self,
        params: ParamsDict,
        batch: BatchData
    ) -> Array:
        pass