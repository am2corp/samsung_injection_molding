#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class RawDataPropertiesProtocol(tp.Protocol):

    properties:DataFrame[float,Shape['1, n_prop=9']]
    pack_holding:DataFrame[float,Shape['2, time/pressure=2']]
#%%
class FeatProperties(tp.NamedTuple):

    properties: Array[float, Shape['1, n_prop=9']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataPropertiesProtocol) -> "FeatProperties":
        """ Scaling properties """
        
        properties = raw_data.properties
        scaler_factor = np.array([1e-3,1e-3,1e-2,1e-2,1,1e-2,1e-2,1e-3,1e-2])

        properties[['Tau','D1']] = np.log(properties[['Tau','D1']])

        properties_scaled = scaler_factor * properties.values

        return cls(
            properties=properties_scaled
        )
    
#%%
class FeatPropertiesWithPackHolding(tp.NamedTuple):

    properties: Array[float, Shape['1, n_prop=10']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataPropertiesProtocol) -> "FeatProperties":
        """ Scaling properties """
        
        assert isinstance(raw_data.pack_holding,pd.DataFrame), " \'Pack_holding_control.csv\' is not provided while preprocessing"

        properties = raw_data.properties
        scaler_factor = np.array([1e-3,1e-3,1e-2,1e-2,1,1e-2,1e-2,1e-3,1e-2])

        properties[['Tau','D1']] = np.log(properties[['Tau','D1']])

        properties_scaled = scaler_factor * properties.values

        packing_scale_factor = 1e-1
        packing_pressure = raw_data.pack_holding.iloc[1:2,0:1] # in MPa
        packing_pressure_scaled = packing_pressure * packing_scale_factor
        properties_scaled = np.concatenate([properties_scaled,packing_pressure_scaled],axis=-1).astype(float)

        return cls(
            properties=properties_scaled
        )