from typing import Dict, Tuple, Optional, List
from jaxtyping import Array, Float, Int, Bool

import numpy as np

#%%

"""
    Vectorized conditions to evaluate if a VALVES are open at each time-step given node filling information
"""

def get_trigger_condition(
        position: Float[Array,'N 3'],
        filled: Float[Array,'N'],
        trigger_position: Float[Array,'M 3'],
        threshold: float,
) -> Bool[Array,'M T']:
    position = position[None]
    trigger_position = trigger_position[:,None]
    
    dist = np.sum(np.abs(position - trigger_position), axis=-1)
    min_idx = np.argmin(dist, axis=-1)
    condition = filled[min_idx] > threshold

    return condition

# tcond = trigger_condition(position = position,
#                   filled = temperature,
#                   trigger_position = trigger_position,
#                   threshold=0.0
#                   )

#%%

def get_time_condition(
        valve_time: Float[Array, 'M 2'],
        ts: Float[Array,'T']
) -> Tuple[Bool[Array,'M T'],Bool[Array,'M T']]:
    
    ts = np.expand_dims(ts,axis=0)
    open_condition = np.less_equal(valve_time[:,[0]],ts)
    close_condition = np.greater(valve_time[:,[1]], ts)

    return open_condition.astype(bool), close_condition.astype(bool)

# ocond,ccond = time_condition(valve_time = valve_oc,
#                ts=ts)

def get_init_conditions(
        valve_init: Bool[Array, 'M'],
        ts: Float[Array,'T'],
) -> Bool[Array, 'M T']:
    """
        At time=0, init valves are necessarily open 
    """

    M = valve_init.shape[0]
    T = ts.shape[0]
    icond = np.zeros((M,T))
    icond[valve_init,0] = 1.
    return icond

# icond = init_conditions(valve_init.astype(bool).flatten(),ts)

#%%

def get_all_close_conditions(
        filled: Float[Array,'N T'],
        threshold: float,
        M: int,
) -> Bool[Array,'M T']:
    """
        If all the nodes (N) are filled, then valves are consiedered as closed
    """

    T = filled.shape[1]
    condition = np.zeros((M,T))
    closed_ts = np.equal((filled > threshold).sum(axis=0),filled.shape[0])
    condition[:,closed_ts] = 1

    return condition.astype(bool)

# acond = all_close_conditions(temperature,0.0,M = icond.shape[0])
#%%

def make_valve_mask(
    position: Float[Array,'N 3'],
    temperature: Float[Array,'N T'],
    trigger_position: Float[Array,'M 3'],
    trigger_type: Int[Array,'M'],
    threshold: float,
    valve_time: Float[Array,'M 2'],
    valve_init: Bool[Array, 'M'],
    ts: Float[Array,'T']
) -> Bool[Array,'M T']:
    
    M = len(valve_init)
    icond = get_init_conditions(
        valve_init = valve_init.astype(bool).flatten(),
        ts = ts)
    
    ocond,ccond = get_time_condition(
        valve_time = valve_time,
        ts=ts)
    
    tcond = get_trigger_condition(
        position = position,
        filled = temperature,
        trigger_position = trigger_position,
        threshold= threshold)
    
    # OPEN IF: open_time OR trigger_activated OR init_valves => Valve open.
    # OPEN if trigger_type is Flow Front (1) else based on time
    # CLOSE IF: close time reached.
    open_condition = (1-trigger_type) * tcond + (trigger_type) * ocond
    mask = ccond * ( open_condition + icond ).astype(bool)
    # mask = ccond * ( (ocond * tcond) + icond ).astype(bool)

    # If every nodes are filled, valves are closed
    acond = get_all_close_conditions(temperature,threshold,M=M)
    mask = np.logical_not(acond) * mask
    
    return mask
    
#%%

"""
    Random time sampling including open times in sampling.
    Open times are included only if triggers are not activated.
"""

def sample_random_time_step(
        fill_time: float,
        points: int,
        ts: Float[Array, 'T'],
        change_ind: Int[Array, 'M']
) -> Float[Array,'points']:

    change_time = ts[change_ind]
    
    if len(ts) > points:
        regular_grid = np.linspace(0,fill_time,points+1)

        left_bound = np.less_equal(regular_grid[:-1][:,None],ts[None])
        right_bound = np.greater(regular_grid[1:][:,None],ts[None])
        n_samp_per_seq = np.logical_and(
            left_bound,
            right_bound).sum(axis=1)
        right_idx = n_samp_per_seq.cumsum()

        eps = np.random.randint(1,n_samp_per_seq+1)

        irregular_grid_ind = right_idx - eps
        irregular_grid_ind[0] = 0
        irregular_grid_ind[-1] = right_idx[-1]
        irregular_grid = ts[irregular_grid_ind]

        time_diff = abs(change_time[None] - irregular_grid[:,None])
        slice_ind = np.argmin(time_diff, 0)
        irregular_grid_ind[slice_ind] = change_ind
        
    else:
        
        irregular_grid_ind = np.arange(0, change_ind[-1])
    
    return irregular_grid_ind


def filter_open_time(
        valve_oc: Float[Array,"M 2"],
        trigger_condition: Bool[Array,'M T'],
        ts: Float[Array, "T"]
)-> Float[Array,'K']:
    """
        Select open times iff triggers are not activated before open time for corresponding valves.
    """
    
    open_times = np.unique(valve_oc[:,0])
    open_times = open_times[np.isin(open_times,ts,invert=True)]
    valve_open_at = np.equal(np.expand_dims(valve_oc[:,0],axis=1),np.expand_dims(open_times,axis=0))
    closest_idx = np.argmin(np.less_equal(np.expand_dims(ts,axis=1),np.expand_dims(open_times,axis=0)),axis=0) - 1
    
    keep_open_time = np.ones_like(open_times).astype(bool)
    for ti in range(len(open_times)):
        gates_at = valve_open_at[:,ti]
        already_open = trigger_condition[gates_at,closest_idx[ti]].sum() == gates_at.sum(axis=0)
        if already_open:
            keep_open_time[ti] = False

    return open_times[keep_open_time]


def filter_close_time(valve_oc: Float[Array,'M 2'],
                      fill_time:float
                      ) -> Float[Array,'K']:
    
    close_times = np.unique(valve_oc[:,1])
    return close_times[close_times<fill_time]

#%%

def add_times(
        ts: Float[Array,'T'],
        new_times: Float[Array,'K'],
        ts_index: Optional[Float[Array,'T']] = None
)->Tuple[Float[Array,'T+K'],Float[Array,'T+K']]:

    """
       Insert new_times in time_step (ts) and retrun the indices where 'nan' values represent the inserted positiion.
    """

    if ts_index is None:
        ts_index = np.arange(ts.shape[0])

    # Add only times not in original time-steps
    new_times = new_times[np.isin(new_times,ts,invert=True)]
    insert_pos = np.searchsorted(ts,new_times)
    ts = np.insert(ts,obj = insert_pos, values = new_times)

    # Indices corresponding to the original time_step
    ts_index = np.insert(ts_index.astype(float), obj = insert_pos, 
                         values = np.full(shape=len(insert_pos),fill_value = np.nan))

    return ts,ts_index

def update_mask(
        mask: Bool[Array,'M T'],
        ts_index: Bool[Array,'T + k']
) -> Bool[Array,'M T+k']:
    """
        Insert valve situation (open/close) in mask based on the indices having 'nan' in inserted position
    """
    assert mask.shape[1]<=ts_index.shape[0], "Time step length must be greater than the time step in the mask"

    insert_at = np.where(np.isnan(ts_index))[0]
    insert_value = mask[:,insert_at+1]
    new_mask = np.insert(mask,obj = insert_at,values = insert_value,axis=1)
    return new_mask

def get_evals(
        ts_index: Float[Array,'T']
) -> Bool[Array,'T']:
    
    return np.logical_not(np.isnan(ts_index))