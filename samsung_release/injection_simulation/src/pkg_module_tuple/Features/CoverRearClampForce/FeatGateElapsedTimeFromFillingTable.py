#%%
import typing as tp

import pandas as pd
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array, Shape

from injection_simulation.src.pkg_module_tuple.utils.LogFile import get_open_close_table

#%%
class FeatGatesTimestampInput(tp.NamedTuple):

    raw_gates:pd.DataFrame
    raw_filling_table:pd.DataFrame
    raw_vgc:pd.DataFrame
    timestamp: Array[float,Shape['n_ts']]

#%%
class FeatGateElapsedTimeFromFillingTable(tp.NamedTuple):
    """
    Calculates elapsed time features for gates relative to timestamps.
    """
    valves_times: Array[float, Shape['n_valves, n_ts, open/close=2']] # (time_since_open, time_since_close)
    gates_times: Array[float, Shape['n_gates, n_ts, open/close=2']]=None # (time_since_open, time_since_close)

    @classmethod
    def from_array(
        cls,
        raw_gates:pd.DataFrame,
        raw_filling_table:pd.DataFrame,
        raw_vgc:pd.DataFrame,
        timestamp: Array[float,Shape['n_ts']],
    ) -> "FeatGateElapsedTimeFromFillingTable":
        
        return cls.from_featdata(
                FeatGatesTimestampInput(
                    raw_gates=raw_gates,
                    raw_filling_table=raw_filling_table,
                    raw_vgc=raw_vgc,
                    timestamp=timestamp
            )
        )

    @classmethod
    def from_featdata(cls, feat_data: FeatGatesTimestampInput) -> "FeatGateElapsedTimeFromFillingTable":

        valve_openclose_triggered_time = cls._get_valve_openclose_triggered_time_from_filltime_table(
                                                    filling_table=feat_data.raw_filling_table,
                                                    vgc=feat_data.raw_vgc)
        
        gates_codes = feat_data.raw_gates['ValveGateController'].astype('category').cat.codes

        gate_openclose_triggered_time = valve_openclose_triggered_time.loc[gates_codes].values

        gate_open_close_elapsed_time = cls._compute_elapsed_time(
            timestamp=feat_data.timestamp,
            gate_open_close_time=gate_openclose_triggered_time
        )

        return cls(
            valves_times=valve_openclose_triggered_time.values,
            gates_times=gate_open_close_elapsed_time
        )

    @classmethod
    def _get_valve_openclose_triggered_time_from_filltime_table(cls,
                                                    filling_table:pd.DataFrame,
                                                    vgc: pd.DataFrame
                                                    ) -> pd.DataFrame:

        vgc_names = vgc['Name'].sort_values()

        _, valve_open_close_time = get_open_close_table(fillingtable=filling_table,
                                    vgc_names=vgc_names,
                                    max_ftime=30)
        
        valve_open_close_time.index = valve_open_close_time.index.astype('category').codes

        return valve_open_close_time

    @classmethod
    def _compute_elapsed_time(cls,
                            timestamp: Array[float,Shape['n_ts']],
                            gate_open_close_time: Array[float,Shape['n_gates, open/close=2']]
                            ) -> Array[float, Shape['n_gates, n_ts, open/close=2']]:
        """
        Features computed are:
        1. Time since gate opened (clipped at 0).
        2. Time since gate closed (clopped at 0 and also 0 if never opened).
        """
        
        gate_open_time = gate_open_close_time[:,0]
        gate_close_time = gate_open_close_time[:,1]

        opened_time = (timestamp[...,None] - gate_open_time.flatten()[None])
        opened_time = np.where(opened_time<0,0,opened_time)

        max_opened_time = (gate_close_time - gate_open_time)
        max_opened_time = np.tile(max_opened_time[None],reps=(len(opened_time),1))

        opened_time = np.minimum(opened_time,max_opened_time)

        closed_time = (timestamp[...,None] - gate_close_time.flatten()[None])
        closed_time = np.maximum(closed_time,0)
        
        gate_times = np.stack([opened_time,closed_time],axis=-1)

        return gate_times