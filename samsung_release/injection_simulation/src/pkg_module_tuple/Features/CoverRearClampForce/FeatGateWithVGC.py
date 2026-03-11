#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame
#%%
class RawDataGatesVGCProtocol(tp.Protocol):

    gates:pd.DataFrame
    vgc:pd.DataFrame
    coordinates: pd.DataFrame

#%%
class FeatGateWithVGC(tp.NamedTuple):

    coordinates: Array[float, Shape['n_gates, xyz']]
    init_state: Array[int, Shape['n_gates']] # binary int
    open_close_time: Array[float, Shape['n_gates, 2']]
    delay: Array[float,Shape['n_gates']]
    trigger_coord: Array[float,Shape['n_gates, xyz']]
    valve_code: Array[int, Shape['n_gates']]
    trigger_node_index: Array[int,Shape['n_gates']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataGatesVGCProtocol) -> "FeatGateWithVGC":
        """Merge Gates and Valve Gate Controllers based on the Valve Names

        """

        gates = raw_data.gates
        vgc = raw_data.vgc
        coordinates = raw_data.coordinates

        vgc = cls._merge_vgc_TriggerCoord(vgc=vgc,
                                        coordinates=coordinates)

        gates = cls._merge_gate_vgc(gates=gates,
                                    vgc=vgc)

        # Remove -1 values for time indicator
        gate_open_close = np.maximum(gates[['OpenAt','CloseAt']].values,0)
        gate_delay = np.maximum(gates['DelayTime'].values,0)

        return cls(
            coordinates=gates[['X','Y','Z']].values,
            init_state=gates['InitialStateOfValveGate'].values,
            open_close_time=gate_open_close,
            delay=gate_delay,
            trigger_coord=gates[['Trigger_X','Trigger_Y','Trigger_Z']].values,
            valve_code=gates['ValveGateController'].values,
            trigger_node_index=gates['AtNodeNo'].values
        )
    
    @classmethod
    def _merge_vgc_TriggerCoord(cls,
                                vgc: pd.DataFrame,
                                coordinates: pd.DataFrame
                                ) -> pd.DataFrame:

        vgc = pd.merge(vgc, coordinates[['X','Y','Z']], left_on='AtNodeNo', right_index=True, how='left')
        vgc = vgc.rename(columns={"X":"Trigger_X",
                        "Y":"Trigger_Y",
                        "Z":"Trigger_Z"})
        
        return vgc
    
    @classmethod
    def _merge_gate_vgc(cls,
                        gates: pd.DataFrame,
                        vgc: pd.DataFrame
                        ) -> pd.DataFrame:

        gates = pd.merge(gates, vgc.rename(columns={'Name': 'ValveGateController'}), on='ValveGateController', how='left')

        _mask = gates['Trigger_X'].isnull()
        gates.loc[_mask, 'Trigger_X'] = gates.loc[_mask, 'X']
        gates.loc[_mask, 'Trigger_Y'] = gates.loc[_mask, 'Y']
        gates.loc[_mask, 'Trigger_Z'] = gates.loc[_mask, 'Z']

        gates['ValveGateController'] = gates['ValveGateController'].astype('category').cat.codes

        _columns = ['X','Y','Z', 
                'InitialStateOfValveGate', 'Trigger', 'OpenAt', 'CloseAt', 'DelayTime',
                'AtNodeNo', 'Trigger_X', 'Trigger_Y', 'Trigger_Z','ValveGateController']

        return gates[_columns]



