#%%

from model_pkg.ij_types import Array, Shape
import typing as tp

import jax
import jax.numpy as jnp



#%%
class NodeKCovariance():

    def add_self_loop(self,
                    senders: Array[int,Shape['n_edges']],
                    receivers: Array[int,Shape['n_edges']],
                    n_nodes: int,
                    ) -> tp.Tuple[Array[int,Shape['n_edges + n_node']],
                                    Array[int,Shape['n_edges + n_node']],]:
        
        self_idx = jnp.arange(n_nodes)

        senders_w_self = jnp.concatenate([senders,self_idx])
        receivers_w_self = jnp.concatenate([receivers,self_idx])

        return senders_w_self, receivers_w_self

    def compute_center(self,
                coordinates: Array[float,Shape['n_node, xyz']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']]
                ) -> Array[float,Shape['n_node, xyz']]:
        
        n_nodes = coordinates.shape[0]

        degrees = jax.ops.segment_sum(data=jnp.ones_like(senders),
                                    segment_ids=receivers,
                                    num_segments=n_nodes)
        degrees = jnp.nan_to_num(degrees,1)

        coordinates_avg = jax.ops.segment_sum(data=coordinates[senders],
                                            segment_ids=receivers,
                                            num_segments=n_nodes)
        mu = coordinates_avg / jnp.expand_dims(degrees,axis=-1)

        return mu

    def compute_outer(self,
                coordinates: Array[float,Shape['n_node, xyz']],
                mu: Array[float,Shape['n_node, xyz']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']],
                k:int):
        
        id_sorted = jnp.argsort(receivers)
        # receivers_sorted = receivers[id_sorted]
        senders_sorted = senders[id_sorted]
        diff = jnp.reshape(coordinates[senders_sorted],(k+1,-1,3)) - jnp.reshape(mu[senders_sorted],(k+1,-1,3))
        diff = diff.swapaxes(0,1)
        coordinates_outer = jnp.matmul(diff.swapaxes(1,2),diff)

        return coordinates_outer

    def __call__(self, 
                coordinates: Array[float,Shape['n_node, xyz']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']],
                k:int):

        assert senders.shape[0] % k ==0, "Correlation matrix can be only computed for knn Graph"

        n_nodes = coordinates.shape[0]
        senders,receivers = self.add_self_loop(senders=senders,
                                                receivers=receivers,
                                                n_nodes=n_nodes)

        mu = self.compute_center(coordinates=coordinates,
                                senders=senders,
                                receivers=receivers)

        coordinates_outer = self.compute_outer(
            coordinates=coordinates,
            mu=mu,
            senders=senders,
            receivers=receivers,
            k=k
        )

        coordinates_cov = coordinates_outer / k

        return coordinates_cov