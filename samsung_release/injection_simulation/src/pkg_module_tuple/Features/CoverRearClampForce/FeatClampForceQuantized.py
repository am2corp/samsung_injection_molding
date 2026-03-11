# %%
import typing as tp

import pandas as pd
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

# %%
class FeatClampFroceQuantizedInput(tp.NamedTuple):

    clampforce: DataFrame[float, Shape["n_times,time/value=2"]]
    timestamp: Array[float, Shape["n_ts"]]
    time_max: float

# %%
class FeatClampForceQuantized(tp.NamedTuple):
    """
    Transform Clampforce data into trainable sequential data.
    Available clampfroce data are matched to the corresponding timestamp.
    """

    clampforce_quant: Array[float, Shape["n_ts, 1"]]
    is_trainable_ts: Array[int, Shape["n_ts"]]

    clampforce_raw: Array[float, Shape["n_times, time/value=2"]]

    @classmethod
    def from_array(
        cls,
        clampforce: DataFrame[float, Shape["n_times,time/value=2"]],
        timestamp: Array[float, Shape["n_ts"]],
        time_max:float,
    ) -> "FeatClampForceQuantized":

        return cls.from_featdata(
            FeatClampFroceQuantizedInput(
                clampforce=clampforce,
                timestamp=timestamp,
                time_max=time_max,
            )
        )

    @classmethod
    def from_featdata(
        cls, feat_data: FeatClampFroceQuantizedInput
    ) -> "FeatClampForceQuantized":

        clampforce_df = feat_data.clampforce
        clampforce_df = clampforce_df[clampforce_df['Time']<feat_data.time_max]

        cf_time = feat_data.clampforce["Time"].values
        cf_value = feat_data.clampforce["Value"].values
        timestamp = feat_data.timestamp

        is_trainable_ts = np.zeros_like(timestamp)
        clampforce_quant = np.zeros_like(timestamp)

        idx_matching = np.searchsorted(timestamp, cf_time, side='right')

        idx_to_keep = np.logical_and(idx_matching < len(timestamp),idx_matching>=0)
        idx_matching = idx_matching[idx_to_keep]
        value_matching = cf_value[idx_to_keep]

        # Process duplicated indices. Taking the maximum within the time window
        matching_df = pd.DataFrame(data=value_matching,index=idx_matching,columns=['Value'])
        matching_max_df = matching_df.groupby(by=matching_df.index).max()
        idx_matching = matching_max_df.index.values
        value_matching = matching_max_df['Value'].values.flatten()

        is_trainable_ts[idx_matching] = 1
        clampforce_quant[idx_matching] = value_matching

        return cls(
            clampforce_quant=clampforce_quant[:,None],
            is_trainable_ts=is_trainable_ts,
            clampforce_raw=feat_data.clampforce.values,
        )
