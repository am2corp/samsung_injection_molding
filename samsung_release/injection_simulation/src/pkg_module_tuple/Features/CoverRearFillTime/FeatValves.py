#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers

#%%
class FeatValvesProtocol(tp.Protocol):

    vgc:pd.DataFrame
    gates:pd.DataFrame
    coordinates:pd.DataFrame

#%%
class FeatValves(tp.NamedTuple):

    valve_trigger_coord: Array[float,Shape['n_valves, xyz']]
    valve_close_time: Array[float,Shape['n_valves,1']]
    valve_delay_time: Array[float,Shape['n_valves,1']]
    valve_init_state: Array[int,Shape['n_valves,1']]

    valve_gate_coordinates: tp.List[Array[int,Shape['n_gates, xyz']]]

    @classmethod
    def from_rawdata(cls, raw_data: FeatValvesProtocol) -> "FeatValves":
        
        coord = raw_data.coordinates
        vgc = raw_data.vgc
        vgc = vgc.sort_values('Name')

        gates = raw_data.gates

        is_init = vgc['InitialStateOfValveGate'] == 1

        valve_trigger_id = vgc['AtNodeNo']
        valve_trigger_id = valve_trigger_id[~is_init]

        valve_trigger_coord = np.zeros((len(vgc),3))
        valve_trigger_coord[is_init] = np.nan
        trigger_coord = coord.loc[valve_trigger_id]
        valve_trigger_coord[is_init==False] = trigger_coord.values

        valve_close_time = np.maximum(vgc['CloseAt'].values,0)
        valve_delay_time = np.maximum(vgc['DelayTime'].values,0)
        valve_init_state = vgc['InitialStateOfValveGate'].values

        valve_gate_coordinates = list()

        for vname in vgc['Name']:
            gates_coord = gates[gates['ValveGateController'] == vname][['X','Y','Z']].values
            valve_gate_coordinates.append(gates_coord)

        return cls(
            valve_trigger_coord=valve_trigger_coord,
            valve_close_time=valve_close_time,
            valve_delay_time=valve_delay_time,
            valve_init_state=valve_init_state,
            valve_gate_coordinates = valve_gate_coordinates
        )