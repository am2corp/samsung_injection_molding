#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class RawDataPropertiesProtocol(tp.Protocol):

    properties:DataFrame[float,Shape['1, n_prop=9']]

#%%
class FeatProperties(tp.NamedTuple):

    properties: Array[float, Shape['1, n_prop=9']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataPropertiesProtocol) -> "FeatProperties":
        """ Scaling properties """
        
        properties = raw_data.properties
        scaler_factor = np.array([10,1e-3,1e-2,1e-2,1,1e-2,1e-2,1e-3,1e-2])

        properties[['Tau','D1']] = np.log(properties[['Tau','D1']])

        properties_scaled = scaler_factor * properties.values

        return cls(
            properties=properties_scaled
        )