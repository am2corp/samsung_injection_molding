#%%
import typing as tp

import pandas as pd
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class FeatGateElapsedTimeFromFillTimeInput(tp.NamedTuple):

    trigger_node_index: Array[int,Shape['n_gates']]
    gates_delay: Array[float,Shape['n_gates']]
    gates_open_close_time: Array[float,Shape['n_gates, open/close=2']]

    filltime: DataFrame[float,Shape['n_node, 1']]
    timestamp: Array[float,Shape['n_ts']]

#%%
class FeatGateElapsedTimeFromFillTime(tp.NamedTuple):

    gates_triggered_openclose_time: Array[float, Shape['n_gates, open/close=2']]
    gates_times: Array[float,Shape['n_ts, n_gates, open/close=2']]

    @classmethod
    def from_array(cls,
                    trigger_node_index: Array[int,Shape['n_gates']],
                    gates_delay: Array[float,Shape['n_gates']],
                    gates_open_close_time: Array[float,Shape['n_gates, open/close=2']],
                    filltime: DataFrame[float,Shape['n_node, 1']],
                    timestamp: Array[float,Shape['n_ts']]
                ) -> "FeatGateElapsedTimeFromFillTime":
        
        return cls.from_feat(
            FeatGateElapsedTimeFromFillTimeInput(
                trigger_node_index=trigger_node_index,
                gates_delay=gates_delay,
                gates_open_close_time=gates_open_close_time,
                filltime=filltime,
                timestamp=timestamp,
            )
        )

    @classmethod
    def from_feat(cls, feat_data: FeatGateElapsedTimeFromFillTimeInput) -> "FeatGateElapsedTimeFromFillTime":

        trigger_node_index = feat_data.trigger_node_index
        gates_open_time, gates_close_time = feat_data.gates_open_close_time[:,0],feat_data.gates_open_close_time[:,1]

        gates_triggered_open_time = cls._get_gates_triggered_open_time_from_filltime(filltime=feat_data.filltime,
                                                trigger_node_index=trigger_node_index,
                                                gates_open_time=gates_open_time,
                                                gates_delay=feat_data.gates_delay)

        gates_triggered_openclose_time = np.stack([gates_triggered_open_time,gates_close_time],axis=1)

        gates_times = cls._compute_elapsed_time(
            timestamp=feat_data.timestamp,
            gate_open_close_time=gates_triggered_openclose_time,
        )

        return cls(
            gates_triggered_openclose_time = gates_triggered_openclose_time,
            gates_times=gates_times
        )

    @classmethod
    def _get_gates_triggered_open_time_from_filltime(cls,
                                        filltime: pd.DataFrame,
                                        trigger_node_index: Array[int,Shape['n_gates']],
                                        gates_delay: Array[float,Shape['n_gates']],
                                        gates_open_time:Array[float,Shape['n_gates']]
                                        ) -> Array[float,Shape['n_gates']]:
        
        is_init_gate = trigger_node_index==-1
        trigger_gate_idx = np.where(~is_init_gate)[0]
        
        trigger_node_wo_init_index = trigger_node_index[~is_init_gate]

        try:
            trigger_node_filltime = filltime.loc[trigger_node_wo_init_index].values.flatten()

        except:
            is_avialable = np.isin(trigger_node_wo_init_index,filltime.index)
            raise ValueError(f"Cannot find Trigger filltime in FillTime Dataframe. Trigger ids = {np.unique(trigger_node_wo_init_index[np.logical_not(is_avialable)])}")

        gates_trigger_open_time = trigger_node_filltime + gates_delay[~is_init_gate]

        gates_open_time_w_triggers = gates_open_time
        gates_open_time_w_triggers[trigger_gate_idx] = gates_trigger_open_time

        return gates_open_time_w_triggers
    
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