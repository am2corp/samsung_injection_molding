import pandas as pd
import numpy as np

from typing import Tuple, Optional, Literal, TypedDict
from jaxtyping import Float, Array, Bool, Int

import warnings

class TSampler():

    def __init__(self,
                 temperature: pd.DataFrame, #(N, Timesteps)
                 mask: pd.DataFrame, # (G, timesteps)
                 is_oc_time: Bool[Array,'timesteps'],
                 position: Optional[Float[Array,'N 3']] = None,
                 batch_size: int =1,
                 pad_zeros: bool = False,
                 ) -> None :
    
        """
            Clss for sub-sampling nodes and the time steps.
            Call *self.sample_random_time_step()* to sample the timesteps.
            Call *self.sample_random_nodes()* to sample the nodes. For node-sampling, the position data must be provided.
        
            INPUT:
                temperature:    DataFrame (N,T) temperature for each node along the time steps
                mask:           DataFrame (G,T) Binary data indicating when the gate is open(=1) or close(=0)
                is_oc_time      Array     (T,)  Boolean indicating if the time-step correspond to the opening/closing time of any gate
                position        Array     (N,3) Node position
                batch_size      int       (,)   Batch size when sampling
                pad_zeros:      bool      (,)   If True, time-step=0 is added
        """
        
        if isinstance(temperature,pd.DataFrame) and isinstance(mask,pd.DataFrame):
            if (temperature.columns != mask.columns).any():
                warnings.warn("Not corresponding Temperature time-steps and mask time-stpes")

        self.batch_size = batch_size
        self.mask = mask
        self.is_oc_time = is_oc_time
        self.temperature = np.array(temperature)
        self.position = None if position is None else np.array(position)
        self.pad_zeros = pad_zeros

        # Randomized time information
        self.time_steps = None
        self.time_idx = None

        # If position is given, sampling also the nodes
        self.node_idx = np.arange(self.temperature.shape[0])[None] # By default return all nodes

    def sample_random_time_step(self,
                                points: int=50,
                                how:    Literal['random', 'near']='random') -> None:

        if how == 'random':
            self.time_idx, self.time_steps=self._sample_random_eps_time_step(points=points)
        elif how == 'near':
            self.time_idx, self.time_steps=self._sample_oc_near_time_step(points_max=points)
        else:
            raise NotImplementedError

    def _sample_random_eps_time_step(self,
                                 points: int = 0
    ) -> Tuple[Int[Array,"T_sample"],Float[Array,"T_sample"]]:
        
        ts_initial =self.mask.columns.values
        ts = ts_initial[np.logical_not(self.is_oc_time)]
        fill_time = ts[-1].item()
        valve_oc_time = self.mask.columns.values[self.is_oc_time]
        points = points - self.is_oc_time.sum()

        if len(ts) > points:

            regular_grid = np.linspace(0,fill_time,points+1)

            left_bound = np.less_equal(regular_grid[:-1][:,None],ts[None])
            right_bound = np.greater(regular_grid[1:][:,None],ts[None])
            n_samp_per_seq = np.logical_and(
                left_bound,
                right_bound).sum(axis=1)
            right_idx = n_samp_per_seq.cumsum()

            # Remove the sequence without available time-step
            available = (n_samp_per_seq!=0)
            right_idx = right_idx[available]
            n_samp_per_seq = n_samp_per_seq[available]

            # Randomly choose index available within left_bound - right_bound
            eps = np.random.randint(1,n_samp_per_seq+1)

            irregular_grid_ind = right_idx - eps
            irregular_grid_ind[0] = 0
            irregular_grid_ind[-1] = right_idx[-1]

            # Add removed sequence by taking random idx
            additional_idx = np.setdiff1d(np.arange(1,len(ts)-1),irregular_grid_ind)
            n_idx_add = max(0,points - available.sum())
            if n_idx_add > 0:
                idx_add = np.random.choice(additional_idx,size=n_idx_add,replace=False)
                irregular_grid_ind = np.sort(np.concatenate([irregular_grid_ind,idx_add]))

            # Add Open/Close Time in timestep
            ts_random = ts[irregular_grid_ind]
            oc_time_add = valve_oc_time
            ts_random = np.sort(np.concatenate([ts_random,oc_time_add]))
            ts_random_idx = np.where(np.isin(ts_initial,ts_random))[0]

            time_steps = ts_random
            time_idx = ts_random_idx

        else:
            time_steps = ts_initial   
            time_idx = np.arange(0, len(ts_initial))

        return time_idx, time_steps

    def _sample_oc_near_time_step(self,
                                 points_max: int = 0
    ) -> Tuple[Int[Array,"T_sample"],Float[Array,"T_sample"]]:
        
        oc_time_idx = np.where(self.is_oc_time)[0]
        # -1,1 time step from opening/closing
        before_idx = oc_time_idx - 1
        after_idx = oc_time_idx + 1

        # Choose 1 time step between opening/closing
        low_bound = oc_time_idx[:-1] + 2
        up_bound = oc_time_idx[1:] - 1
        valid = low_bound<up_bound
        low_bound = low_bound[valid]
        up_bound = up_bound[valid]
        btw_ip_idx = np.floor((up_bound + low_bound) / 2).astype(int)

        time_idx = np.concatenate([oc_time_idx,btw_ip_idx,before_idx,after_idx])
        time_idx = time_idx[np.logical_and(time_idx>=0,time_idx<len(self.is_oc_time))]

        # Add first and last index if not added
        if not(0 in time_idx):
            time_idx = np.insert(time_idx,0,0)
        last_idx = len(self.is_oc_time) - 1
        if not(last_idx in time_idx):
            time_idx = np.insert(time_idx,len(time_idx),last_idx)

        # Additional points if necessary
        if len(time_idx) < points_max:
            n_add_points = points_max - len(time_idx)
            candidate_idx = np.setdiff1d(np.arange(last_idx),time_idx)
            if n_add_points > len(candidate_idx):
                add_idx = candidate_idx
            else:
                add_idx = np.random.choice(candidate_idx,size = n_add_points,replace=False,)
            time_idx = np.concatenate([time_idx,add_idx])

        time_idx = np.unique(time_idx)
        time_steps = self.mask.columns.values[time_idx]

        return time_idx, time_steps

    def sample_random_nodes(self,
                            points: int = 2000) -> None:
        
        if not(self.position is None) and (points>0):
            N = self.position.shape[0]
            self.node_idx = np.stack([np.random.choice(a=N, size = points,replace=False) for b in range(self.batch_size)],axis=0)

    def get_sampled_temperature(self) -> Tuple[
                                            Float[Array,'time_sample'],
                                            Float[Array,"batch N time_sample"],
                                            Bool[Array,"batch time_sample"],
                                            Bool[Array,"batch G time_sample"]
                                            ]:
        """
            Return Subsampled Time steps and corresponding temperautre.
            Additionaly, a boolean array indicating if the temperature value is available for each time index and the mask are returned.
        """

        ts = self.time_steps
        temp_sample = self.temperature[self.node_idx][...,self.time_idx]
        is_available = np.logical_not(np.isnan(temp_sample).all(axis=1))
        mask = self.mask.values[...,self.time_idx][None]

        if self.pad_zeros and ts[0]!=0.:
            ts = np.insert(ts,0,0.)
            temp_sample = np.concatenate([np.ones(shape=temp_sample.shape[:-1] + (1,))*np.nan,temp_sample],axis=2)
            is_available = np.concatenate([np.full((is_available.shape[0],1),False),is_available],axis=1)
            mask = np.concatenate([np.zeros(shape=mask.shape[:-1] + (1,)),mask],axis=2)

        return ts, temp_sample, is_available, mask
        
    def get_sampled_position(self) -> Float[Array,"N_sample 3"]:
        assert not(self.position is None), "Position data is not given"

        return self.position[self.node_idx]
        

#%%
"""
    Re-coding TSampler, not tested yet
"""

class Output(TypedDict):
    ts: Float[Array, 'T']
    is_available: Bool[Array, 'T'] # Time step with available temperature

    pos: Float[Array,'M 3']

    temp: Float[Array,'M T']
    mask: Bool[Array,'G T'] # Boolean indicating the gate open/close at eacth time step

class TSampler2():

    def __init__(self,
                 n_time: int=40,
                 pad_zeros: bool=False,
                 n_node: Optional[int]=None,
                 how: Literal['random', 'near']='random',
    ) -> None :

        self.n_node = n_node
        self.n_time = n_time
        self.pad_zeros = pad_zeros
        self.time_sample_fn = self._random_sample_time_uniform
        if how=='near':
            self.time_sample_fn = self._random_sample_time_near

    def from_data_to_dict(self,
                          pos: Float[Array, "N 3"],
                          ts: Float[Array,'T'],
                          temp: Float[Array,"N T"],
                          is_oc_time: Bool[Array, 'T'],
                          mask: Bool[Array,'G T']
    ) -> Output:
        
        node_idx = np.arange(pos.shape[0])
        if not(self.n_node is None):
            node_idx = np.random.choice(a=pos.shape[0],size=self.n_node,replace=False)
        
        time_idx = self.time_sample_fn(ts, is_oc_time)

        pos = pos[node_idx]
        ts = ts[time_idx]
        temp = temp[node_idx][:,time_idx]
        is_oc_time = is_oc_time[time_idx]
        mask = mask[:,time_idx]
        is_available = np.invert(np.isnan(temp).all(axis=0))

        output = Output(
            ts = ts,
            is_available = is_available,
            pos = pos,
            temp = temp,
            mask = mask
        )
 
        if self.pad_zeros:
            output = self.zero_pad(output)

        return output

    def zero_pad(self,
                 output: Output
    ) -> Output:

        temp = output['temp']
        ts = output['ts']
        is_available = output['is_available']
        mask = output['mask']

        if ts[0]!=0.:
            output['ts'] = np.insert(ts,0,0.)
            output['temp'] = np.concatenate([np.full(shape=(temp.shape[0],1),fill_value=np.nan),temp],axis=1)
            output['is_available'] = np.insert(is_available,0,0.)
            output['mask'] = np.concatenate([np.zeros(shape=(mask.shape[0],1)),mask],axis=1)

        return output

    def _random_sample_time_uniform(self,
                                   ts: Float[Array,'T'],
                                   is_oc_time: Bool[Array,'T']
    ) -> Int[Array,"T_sample"]:
        
        ts_to_sample = ts[np.logical_not(is_oc_time)]
        fill_time = ts[-1].item()
        valve_oc_time = ts[is_oc_time]
        points = self.n_time - is_oc_time.sum()

        if len(ts) > points:

            regular_grid = np.linspace(0,fill_time,points+1)

            left_bound = np.less_equal(regular_grid[:-1][:,None],ts_to_sample[None])
            right_bound = np.greater(regular_grid[1:][:,None],ts_to_sample[None])
            n_samp_per_seq = np.logical_and(
                left_bound,
                right_bound).sum(axis=1)
            right_idx = n_samp_per_seq.cumsum()

            # Remove the sequence without available time-step
            available = (n_samp_per_seq!=0)
            right_idx = right_idx[available]
            n_samp_per_seq = n_samp_per_seq[available]

            # Randomly choose index available within left_bound - right_bound
            eps = np.random.randint(1,n_samp_per_seq+1)

            irregular_grid_ind = right_idx - eps
            irregular_grid_ind[0] = 0
            irregular_grid_ind[-1] = right_idx[-1]

            # Add removed sequence by taking random idx
            additional_idx = np.setdiff1d(np.arange(1,len(ts_to_sample)-1),irregular_grid_ind)
            n_idx_add = max(0,points - available.sum())
            if n_idx_add > 0:
                idx_add = np.random.choice(additional_idx,size=n_idx_add,replace=False)
                irregular_grid_ind = np.sort(np.concatenate([irregular_grid_ind,idx_add]))

            # Add Open/Close Time in timestep
            ts_random = ts[irregular_grid_ind]
            oc_time_add = valve_oc_time
            ts_random = np.sort(np.concatenate([ts_random,oc_time_add]))
            time_idx = np.where(np.isin(ts,ts_random))[0]

        else:
            time_idx = np.arange(0, len(ts))

        return time_idx

    def _random_sample_time_near(self,
                                 ts: Float[Array,'T'],
                                 is_oc_time: Bool[Array,'T']
    ) -> Int[Array,"T_sample"]:
        
        oc_time_idx = np.where(is_oc_time)[0]
        # -1,1 time step from opening/closing
        before_idx = oc_time_idx - 1
        after_idx = oc_time_idx + 1

        # Choose 1 time step between opening/closing
        low_bound = oc_time_idx[:-1] + 2
        up_bound = oc_time_idx[1:] - 1
        valid = low_bound<up_bound
        low_bound = low_bound[valid]
        up_bound = up_bound[valid]
        btw_ip_idx = np.floor((up_bound + low_bound) / 2).astype(int)

        time_idx = np.concatenate([oc_time_idx,btw_ip_idx,before_idx,after_idx])
        time_idx = time_idx[np.logical_and(time_idx>=0,time_idx<len(is_oc_time))]

        # Add first and last index if not added
        if not(0 in time_idx):
            time_idx = np.insert(time_idx,0,0)
        last_idx = len(is_oc_time) - 1
        if not(last_idx in time_idx):
            time_idx = np.insert(time_idx,len(time_idx),last_idx)

        # Additional points if necessary
        if len(time_idx) < self.n_time:
            n_add_points = self.n_time - len(time_idx)
            candidate_idx = np.setdiff1d(np.arange(last_idx),time_idx)
            if n_add_points > len(candidate_idx):
                add_idx = candidate_idx
            else:
                add_idx = np.random.choice(candidate_idx,size = n_add_points,replace=False,)
            time_idx = np.concatenate([time_idx,add_idx])

        time_idx = np.unique(time_idx)

        return time_idx