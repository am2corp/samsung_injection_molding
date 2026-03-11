#%%
import typing as tp

import pandas as pd
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array, Shape

#%%
class FeatUniformTimeStamp(tp.NamedTuple):

    timestamp: Array[float,Shape['n_ts']]

    @classmethod
    def from_arguments(cls, 
                    time_max: float = 10.,
                    time_min: float = 0.01,
                    n_ts:int=100
                    ) -> "FeatUniformTimeStamp":
        return cls(
            timestamp = np.linspace(start=time_min,stop=time_max,num=n_ts)
        )