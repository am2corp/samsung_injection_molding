# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%

# %%
class RawDataElmenet1DProtocol(tp.Protocol):

    element_1d: pd.DataFrame
    gates: pd.DataFrame = None # Optional

# %%

N_MAX_ITERATION = 50

class FeatRunnerDirection(tp.NamedTuple):

    """

    Reeturning Runners Edge direction (senders/receivers) with the distance from initial node.
    Initial node is detected by taking the node having (x=0,y=0) as coordinate.

    runner_raw_senders/receivers correspond to the senders/receiver index in original NodeIndex Reference
    runner_senders/receivers correspond to the senders/receiver index in Runners restrictied Index Reference

    """
    
    runner_raw_senders: Array[int, Shape["n_runner_edge "]]
    runner_raw_receivers: Array[int, Shape["n_runner_edge"]]

    runner_senders: Array[int, Shape["n_runner_edge "]]
    runner_receivers: Array[int, Shape["n_runner_edge"]]

    runner_edge_dist: Array[float, Shape['n_runner_edge']]

    runner_coordinates: Array[float,Shape['n_runner, xyz']]
    runner_dist: Array[float, Shape['n_runner']]
    runner_raw_idx: Array[float,Shape['n_runner']]

    @classmethod
    def from_rawdata(
        cls, raw_data: RawDataElmenet1DProtocol
    ) -> "FeatRunnerDirection":

        element_1d = raw_data.element_1d

        pairs_coordinates_flaten, edge_dist = cls._get_runners_coordinates(element_1d=element_1d)

        unique, unique_idx, inv_idx = np.unique(element_1d[['Node1','Node2']], return_inverse=True, return_index=True)
        pairs = inv_idx.reshape((-1,2))

        runner_coordinates = pairs_coordinates_flaten[unique_idx]

        if raw_data.gates is None:
            initial_node = cls._detect_single_init_node(runner_coordinates=runner_coordinates)

        else:
            initial_node = cls._detect_init_node_from_gates(runner_raw_idx=unique,
                                                            gates=raw_data.gates)

        pairs, dist = cls._loop_for_distance_and_edge_direction(initial_node=initial_node,
                                                    pairs=pairs,
                                                    edge_dist=edge_dist)
        
        pairs_raw_idx = unique[pairs]
        runner_dist = dist

        return cls(
            runner_raw_senders = pairs_raw_idx[:,0],
            runner_raw_receivers = pairs_raw_idx[:,1],
            runner_senders = pairs[:,0],
            runner_receivers = pairs[:,1],
            runner_edge_dist = edge_dist,
            runner_coordinates=runner_coordinates,
            runner_dist = runner_dist,
            runner_raw_idx = unique,
        )

    @classmethod
    def _get_runners_coordinates(cls,
                                element_1d:pd.DataFrame
                                ) -> tp.Tuple:
        
        pairs_coordinates = element_1d[['X_Node1', 'Y_Node1', 'Z_Node1',
                                'X_Node2', 'Y_Node2', 'Z_Node2']].values
        pairs_coordinates_flaten = pairs_coordinates.reshape((-1,3))
        edge_dist = np.linalg.norm(pairs_coordinates[:,:3] - pairs_coordinates[:,3:],axis=-1)

        return pairs_coordinates_flaten, edge_dist

    @classmethod
    def _detect_single_init_node(cls,
                                runner_coordinates: Array[float,Shape['n_runner, xyz']]
                                ) -> Array[int, Shape['n_runner']]:
        
        initial_node =  np.logical_and(runner_coordinates[:,0]==0,runner_coordinates[:,1]==0).astype(int)

        return initial_node
    
    @classmethod
    def _detect_init_node_from_gates(cls,
                                runner_raw_idx: Array[int,Shape['n_runner']],
                                gates: pd.DataFrame,
                                ) -> Array[int, Shape['n_runner']]:

        gates = gates.sort_values(['Z'])
        gates[['X','Y']] = gates[['X','Y']].round(4)

        gates_lowest = gates.groupby(['X','Y']).first().reset_index()

        initial_node = np.isin(runner_raw_idx,gates_lowest['NodeId'].values).astype(int)

        return initial_node


    @classmethod
    def _loop_for_distance_and_edge_direction(cls,
                                                initial_node:Array[int,Shape['n_runner']],
                                                pairs: Array[int,Shape['n_runner_edge, 2']],
                                                edge_dist: Array[float,Shape['n_runner_edge']],
                                                ) -> tp.Tuple[
                                                    Array[int,Shape['n_runner_edge, 2']],
                                                    Array[float,Shape['n_runner']]
                                                ]:
        
        dist = np.full(shape=len(initial_node),fill_value=np.inf,dtype=float)
        init_idx = np.where(initial_node)[0]
        dist[init_idx] = 0.

        pairs = cls._flip_pairs(pairs=pairs.copy(),
                    idx_to_flip=init_idx,
                    freezed_pairs_bool=np.zeros(shape=len(pairs),dtype=bool))

        # Compute distance and determine sender/receiver
        for iteration in range(N_MAX_ITERATION):

            # 1.Distance compute    
            sending_dist = dist[pairs[:,0]] + edge_dist

            freezed_pairs_bool = (sending_dist<np.inf).astype(bool)

            # Jax version
            # dist_upd = jax.ops.segment_min(data=sending_dist,
            #                     segment_ids=pairs[:,1],
            #                     num_segments=len(init_node))

            dist_upd = snp.segment_min(data=sending_dist,
                            segment_ids=pairs[:,1],
                            num_segments=len(initial_node))

            last_activated = ((dist_upd<np.inf) * (dist==np.inf)).astype(bool)
            last_activated_id = np.where(last_activated)[0]

            dist = np.where(last_activated,dist_upd,dist)

            # 2. Flip pairs to obtin sender/receiver
            pairs = cls._flip_pairs(pairs=pairs,
                                    idx_to_flip=last_activated_id,
                                    freezed_pairs_bool=freezed_pairs_bool)
            
            if np.isinf(dist).sum() == 0:
                break # Break if all the distances are computed

        return pairs, dist

    @classmethod
    def _flip_pairs(cls,
            pairs: Array[int,Shape['n_edge, 2']],
            idx_to_flip: Array[int,Shape['n_flip']],
            freezed_pairs_bool: Array[bool,Shape['n_edge']],
            ) -> Array[int,Shape['n_edge,2']]:
        """ If 'idx_to_flip' are in the second column of pairs, then flip them to the first column.
            Used to determine the edge direction (sender/receiver).

        Args:
            pairs (Array[int,Shape[n_edge, 2;]]): pairs of indices representing the edge
            idx_to_flip (Array[int,Shape[n_flip]]): index number to be flipped
            freezed_pairs_bool (Array[bool,Shape[n_edge]]): indicating the pairs to not be flipped. Those are probably already flipped.

        Returns:
            pairs (Array[int,Shape[n_edge, 2;]]): original pairs after the flip operated.
        """
        unfreezed_pairs_bool = (1-freezed_pairs_bool).astype(bool)

        unfreezed_pairs = pairs[unfreezed_pairs_bool]

        pairs_to_flip_bool = np.isin(unfreezed_pairs[:,1],idx_to_flip)
        pairs_to_flip = unfreezed_pairs[pairs_to_flip_bool]
        
        fliped_pairs = pairs_to_flip[:,[1,0]]

        unfreezed_pairs[pairs_to_flip_bool] = fliped_pairs
        pairs[unfreezed_pairs_bool] = unfreezed_pairs

        return pairs

