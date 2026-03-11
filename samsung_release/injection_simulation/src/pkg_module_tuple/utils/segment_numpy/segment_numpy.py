#%%
import numpy as np
from numba import njit

from injection_simulation.src.pkg_module_tuple import Array,Shape

#%%
def segment_min(
                data: Array[float,Shape['n, features']],
                segment_ids: Array[int,Shape['n_segments']],
                num_segments: int = None,
                ) -> Array[float,Shape['n_valves, n_nodes']]:

    is_onedim = False
    if data.ndim==1:
        data = np.expand_dims(data,axis=1)
        is_onedim=True

    if num_segments is None:
        num_segments = np.max(segment_ids) + 1

    dim_features = data.shape[1]

    data_reduced = _segment_min(data=data,
                                segment_ids=segment_ids,
                                num_segments=num_segments,
                                dim_features=dim_features)
    
    if is_onedim:
        data_reduced = data_reduced.flatten()

    return data_reduced

@njit
def _segment_min(
                data: Array[float,Shape['n, features']],
                segment_ids: Array[int,Shape['n_segments']],
                num_segments: int,
                dim_features: int,
                ) -> Array[float,Shape['n_valves, n_nodes']]:

    result = np.full((num_segments, dim_features), np.inf)
    for i in range(len(data)):
        seg = segment_ids[i]
        for d in range(dim_features):
            if data[i, d] < result[seg, d]:
                result[seg, d] = data[i, d]

    return result

def segment_max(
    data: Array[float,Shape['n, features']],
    segment_ids: Array[int,Shape['n_segments']],
    num_segments: int = None,
) -> Array[float,Shape['n_valves, n_nodes']]:
    
    is_onedim = False
    if data.ndim==1:
        data = np.expand_dims(data,axis=1)
        is_onedim=True

    if num_segments is None:
        num_segments = np.max(segment_ids) + 1

    dim_features = data.shape[1]

    data_reduced = _segment_max(data=data,
                                segment_ids=segment_ids,
                                num_segments=num_segments,
                                dim_features=dim_features)
    
    if is_onedim:
        data_reduced = data_reduced.flatten()

    return data_reduced

@njit
def _segment_max(
                data: Array[float,Shape['n, features']],
                segment_ids: Array[int,Shape['n_segments']],
                num_segments: int,
                dim_features: int,
                ) -> Array[float,Shape['n_valves, n_nodes']]:

    result = np.full((num_segments, dim_features), -np.inf)
    for i in range(len(data)):
        seg = segment_ids[i]
        for d in range(dim_features):
            if data[i, d] > result[seg, d]:
                result[seg, d] = data[i, d]

    return result

def segment_sum(
                data: Array[float,Shape['n_nodes,...']],
                segment_ids: Array[int,Shape['n_nodes']],
                num_segments: int = None,
                ) -> Array[float,Shape['n_segment,...']]:
        
    if num_segments is None:
        num_segments = np.max(segment_ids) + 1

    if data.ndim > 1:
        output_shape = (num_segments,) + data.shape[1:]
    else:
        output_shape = num_segments

    result = np.zeros(output_shape, dtype=data.dtype)
    np.add.at(result, segment_ids, data) # In place function

    return result

def segment_mean(
                data: Array[float,Shape['n_nodes,...']],
                segment_ids: Array[int,Shape['n_nodes']],
                num_segments: int = None,
                ) -> Array[float,Shape['n_segment,...']]:
    
    if num_segments is None:
        num_segments = np.max(segment_ids) + 1

    if data.ndim > 1:
        output_shape = (num_segments,) + data.shape[1:]
    else:
        output_shape = num_segments

    sum_result = np.zeros(output_shape, dtype=data.dtype)
    np.add.at(sum_result, segment_ids, data)

    denom_result = np.ones(output_shape, dtype=int)
    np.add.at(denom_result,segment_ids,np.ones_like(data))

    # result = np.where(denom_result!=0,sum_result/denom_result,0)
    result = sum_result / denom_result
    
    return result