# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

# %%


class FeatFillTimeBinaryInput(tp.NamedTuple):

    filltime_df: pd.DataFrame
    node_raw_idx: Array[int, Shape["n_node"]]


class FeatFillTimeBinary(tp.NamedTuple):

    filltime_binary: Array[int, Shape["n_nodes, n_times"]]
    filltime: Array[float, Shape["n_nodes"]]
    timeline: Array[float,Shape['n_imtes']]

    MAX_TIME = 7
    DT = 0.1

    @classmethod
    def from_array(
        cls,
        filltime_df: pd.DataFrame,
        node_raw_idx: Array[int, Shape["n_node"]],
    ) -> "FeatFillTimeBinary":

        return cls.from_featdata(
            FeatFillTimeBinaryInput(filltime_df=filltime_df, node_raw_idx=node_raw_idx)
        )

    @classmethod
    def from_featdata(cls, feat_data: FeatFillTimeBinaryInput) -> "FeatFillTimeBinary":

        filltime_df = feat_data.filltime_df

        filltime_df = cls._complete_filltime_missing(
            filltime_df=filltime_df, index=feat_data.node_raw_idx
        )

        timeline = np.arange(start=0, stop=cls.MAX_TIME + cls.DT, step=cls.DT)
        ft_binary = (filltime_df.values < timeline[1:]) & (
            filltime_df.values >= timeline[:-1]
        )

        ft_binary = np.concatenate([np.zeros((len(ft_binary),1),dtype=int),ft_binary],axis=-1,dtype=int) # (n_nodes, n_times), include initial node blanck state

        return cls(
            filltime = filltime_df.values,
            filltime_binary=ft_binary,
            timeline=timeline
        )

    @classmethod
    def _complete_filltime_missing(
        cls,
        filltime_df: pd.DataFrame,
        index: Array[int, Shape["n_nodes"]],
        max_filltime: float = 30.0,
    ) -> pd.DataFrame:

        index_to_fill = np.setdiff1d(index, filltime_df.index)
        ft_to_fill = pd.DataFrame(
            data=np.full_like(index_to_fill, fill_value=max_filltime),
            index=index_to_fill,
            dtype=float,
            columns=["Value"],
        )
        filltime = pd.concat([filltime_df, ft_to_fill])
        return filltime.loc[index]
