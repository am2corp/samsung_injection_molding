# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class FeatExampleInput(tp.NamedTuple):
    
    input_arr: Array[float,Shape['n_sample, dim_in']]
    aux_arr: Array[int,Shape['n_sample, abc']]

#%%
class FeatExample(tp.NamedTuple):

    features: Array[float,Shape['n_sample, feature_dim']]
    categories: Array[int,Shape['n_sample, category_options']]

    global_features: Array[float,Shape['global_feautre_dim']]

    @classmethod
    def from_feat(
        cls,
        feat_data: FeatExampleInput
    ) -> "FeatExample":

        data = feat_data.input_arr

        ...

        """
            Processing data code
        """

        return cls(
            features=...,
            categories=...,
            globa_features=...,
        )
