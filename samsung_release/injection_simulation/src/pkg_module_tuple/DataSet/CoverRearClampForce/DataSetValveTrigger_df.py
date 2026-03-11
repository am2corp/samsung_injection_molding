#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataVGC import(
    RawDataVGCProtocol, 
    RawDataVGCTrigger
    )

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataGates import(
    RawDataGatesProtocol, 
    RawDataGatesUniqueBottom
    )

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataProperties import (
    RawDataPropertiesProtocol, 
    RawDataPropertiesOnlyFloat
    )

#%%


"""
    Pre-processed data to be used to predict the trigger filltime.
    Clampforce prediction might need quick pre-computed trigger filltime
"""

class DataSetValveTrigger(tp.NamedTuple):
    trigger_features: DataFrame[float,Shape['n_valve_trigger, features']]
    trigger_filltime: Array[float,Shape['n_valve_trigger, 1']] = None # Fill Time

    @classmethod
    def from_dfs(cls,
                coordinates: pd.DataFrame,
                gates: pd.DataFrame,
                vgc: pd.DataFrame,
                properties: pd.DataFrame,
                filltime: pd.DataFrame = None,
                ) -> 'DataSetValveTrigger':

        coordinates_data = coordinates.set_index(['NodeIndex'])[['X','Y','Z']]
        gates_data = RawDataGatesUniqueBottom.from_df(gates_df=gates).gates
        vgc_data = RawDataVGCTrigger.from_df(vgc_df=vgc).vgc
        properties_data = RawDataPropertiesOnlyFloat.from_df(properties_df=properties).properties

        # 1. compute the distance between initial gates and triggers
        trigger_raw_id = vgc_data[vgc_data['AtNodeNo']!=-1]['AtNodeNo'].values
        trigger_coord = coordinates_data.loc[trigger_raw_id]
        init_valve = vgc_data[vgc_data['InitialStateOfValveGate']==1]['Name']
        init_gates = gates_data[np.isin(gates_data['ValveGateController'],init_valve)][['X','Y','Z']]
        dist = np.linalg.norm(init_gates.values[None] - trigger_coord.values[:,None],axis=-1)
        trigger_min_dist = np.min(dist,axis=1)
        
        # 2. Valve setting data
        delay = vgc_data[vgc_data['AtNodeNo']!=-1]['DelayTime']
        flowrate = np.full(shape=trigger_min_dist.shape[0],fill_value=properties_data.iloc[0,0])

        # 3. Gathered data
        trigger_features = np.stack([trigger_min_dist,delay,flowrate],axis=-1)
        trigger_features_df = pd.DataFrame(data=trigger_features,index=trigger_raw_id)

        # 3. Trigger filltime, if target is avialable
        trigger_filltime = None
        if filltime is not None:
            filltime.index = filltime.index.str.replace('N','').astype(int)
            filltime = filltime.sort_index()

            trigger_filltime = filltime.loc[trigger_raw_id]

        return cls(
            trigger_features=trigger_features_df,
            trigger_filltime=trigger_filltime
        )

    @classmethod
    def from_sample_dir(cls,
                        sample_dir:str,
                        load_filltime: bool = False) -> 'DataSetValveTrigger':
        
        coordinates_csv = f"{sample_dir}/coordinates.csv"
        gates_csv = f"{sample_dir}/gates.csv"
        vgc_csv = f"{sample_dir}/valve_gate_controllers.csv"
        properties_csv = f"{sample_dir}/property.csv"
        filltime_csv = f"{sample_dir}/filltime.csv" if load_filltime else None
        
        coordinates = pd.read_csv(coordinates_csv)
        gates = pd.read_csv(gates_csv)
        vgc = pd.read_csv(vgc_csv)
        properties = pd.read_csv(properties_csv)
        filltime = pd.read_csv(filltime_csv) if load_filltime else None

        return cls.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            filltime=filltime,
            )