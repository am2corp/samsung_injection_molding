#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class RawDataClampforce(tp.Protocol):
    clampforce: pd.DataFrame

#%%
class FeatClampForceTimestamp(tp.NamedTuple):

    timestamp: Array[float,Shape['n_ts']]
    clampforce: Array[float,Shape['n_ts']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataClampforce) -> "FeatClampForceTimestamp":

        max_time = 10. # After 10s, the clampforce values are generally not relevent
        clampforce = raw_data.clampforce

        timestamp = cls._subsample_timestamp(clampforce=clampforce)

        timestamp_subsampled = timestamp[timestamp<max_time]

        clampforce_subsampled = clampforce.set_index('Time').loc[timestamp_subsampled].values

        return cls(
            timestamp=timestamp_subsampled,
            clampforce=clampforce_subsampled
        )


    @classmethod
    def _subsample_timestamp(cls,
                            clampforce: pd.DataFrame,
                            dt_thrsh: float=5*1e-2
                            ) -> Array[float,Shape['n_ts']]:
        """
            Drop timestamp too close to the max. clampforce value.
            Closeness is defined by 'dt_treshold'
        """

        ts = clampforce['Time'].values
        cf_values = clampforce['Value'].values

        # Create also time_step indices for later processing
        ts_idx = np.arange(len(ts))

        max_tid = np.argmax(cf_values)
        ts_near = ts[max_tid-1:max_tid+2]

        near_idx = np.array([-1,1])

        diff = ts_near[1:] - ts_near[:-1]

        idx_to_remove = max_tid + near_idx[diff<dt_thrsh]

        ts = np.delete(ts,idx_to_remove)
        ts_idx = np.delete(ts_idx,idx_to_remove)

        return ts

