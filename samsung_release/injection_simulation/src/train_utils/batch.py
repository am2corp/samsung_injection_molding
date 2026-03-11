from typing import TypedDict, List
from jaxtyping import Float, Array, Bool

import numpy as np

from injection_simulation.src.data import Sample, TSampler

#%%
class Batch(TypedDict):

    valve_position: Float[Array, '1 M 3']
    valve_value: Float[Array, '1 M 1']
    valve_mask: Float[Array, '1 M T']
    
    node_value: Float[Array,'1 N 1']
    node_position: Float[Array, '1 N 3']
    delta_t: Float[Array, 'T-1']
    gt: Float[Array, '1 N T']

    available: Bool[Array,'1 T']

#%%
def make_batch(
    sample_ind: int,
    data: List[Sample],
    cut: int = 1,
    node_subsample: int = 30_000,
    grid_sample: int = 40,
    room_temp: float = 0.0,
    temp_scale: float = 0.01
) -> Batch:
    
    sample = data[sample_ind]
    sampler = TSampler(
        temperature=sample.temperature,
        position=sample.position,
        is_oc_time=sample.is_oc_time,
        mask=sample.mask,
        pad_zeros=True,
        batch_size=1
    )
    
    node_subsample = min(node_subsample, sample.position.shape[0])
    sampler.sample_random_nodes(points=node_subsample)
    sampler.sample_random_time_step(points=grid_sample)

    ts, temp, is_available, mask = sampler.get_sampled_temperature()
    # 여기서 temp가 zero_pad 된 상태에서 나옴, zero_pad 값의 available=False
    ts = ts[...,:cut+1]
    is_available = is_available[...,:cut+1]
    temp = temp[...,:cut+1]
    mask = mask[...,:cut+1]

    temp = np.nan_to_num(temp,room_temp)
    position = sampler.get_sampled_position()

    init_node_value = np.zeros(shape=(1,node_subsample,1))
    
    valve_position = sample.gates[['X','Y','Z']].values[None]
    valve_value = np.ones(shape=(1,sample.gates.shape[0],1)) * 240. * temp_scale
    valve_mask = mask[...,:-1]
    node_value = init_node_value
    node_position = position
    delta_t = ts[1:] - ts[:-1]
    gt = temp_scale * temp
    gt = gt[...,1:]
    available = is_available[...,1:]

    batch = Batch(
        valve_position=valve_position,
        valve_value=valve_value, 
        # TODO: 'melting temperature' from property. Temporally, it is constant in this experiment
        valve_mask = valve_mask,
        node_value = node_value,
        node_position=node_position,
        delta_t=delta_t,
        gt=gt,
        available=available
    )
    
    return batch

# def make_batch(
#     sample_ind: int,
#     cut: int,
#     room_temp: float = 0.0
# ) -> Batch:
    
#     return make_batch_base(
#         sample=data[sample_ind],
#         cut=cut,
#         room_temp=room_temp
#     )