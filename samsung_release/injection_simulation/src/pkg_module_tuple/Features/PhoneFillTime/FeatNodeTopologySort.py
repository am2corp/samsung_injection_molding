# %%
import typing as tp

from collections import deque, defaultdict

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers as sr

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatNodeCoordinateType import (
    FeatNodeCoordinateType,
)


# %%
class FeatNodeTopologySortInput(tp.NamedTuple):

    runner_senders: Array[int, Shape["n_edge"]]
    runner_receivers: Array[int, Shape["n_edge"]]
    num_nodes: int


# %%
class FeatNodeTopologySort(tp.NamedTuple):

    runner_idx_sorted: Array[int, Shape["n_node"]]
    runner_parent_map: tp.Dict[int,int]
    runner_edge_map: tp.Dict[tp.Tuple[int,int],int]

    @classmethod
    def from_array(
        cls,
        runner_senders: Array[int, Shape["n_edge"]],
        runner_receivers: Array[int, Shape["n_edge"]],
        num_nodes: int,
    ) -> "FeatNodeTopologySort":
        
        return cls.from_featdata(
            FeatNodeTopologySortInput(
                runner_senders=runner_senders,
                runner_receivers=runner_receivers,
                num_nodes=num_nodes,
            )
        )

    @classmethod
    def from_featdata(
        cls, feat_data: FeatNodeTopologySortInput
    ) -> "FeatNodeTopologySort":

        senders = feat_data.runner_senders
        receivers = feat_data.runner_receivers
        num_nodes = feat_data.num_nodes

        runner_idx_sorted = cls._topological_sort(
            senders=senders,
            receivers=receivers,
            num_nodes=num_nodes,
        )

        parent_map = {
            receiver.item(): sender.item()
            for sender, receiver in zip(senders, receivers)
        }
        edge_feature_index_map = {
            (sender.item(), receiver.item()): i
            for i, (sender, receiver) in enumerate(zip(senders, receivers))
        }

        return cls(
            runner_idx_sorted=runner_idx_sorted,
            runner_parent_map=parent_map,
            runner_edge_map=edge_feature_index_map
        )

    @classmethod
    def _topological_sort(
        cls,
        senders: Array[int, Shape["n_edge"]],
        receivers: Array[int, Shape["n_edge"]],
        num_nodes: int,
    ) -> Array[int, Shape["n_node"]]:
        """
        TOBO added as a feature later.

        Performs a topological sort on a graph. (from root to i)
        Returns:
            list: A list of node indices in topological order.
        """

        in_degree = [0] * num_nodes
        adj = defaultdict(list)
        for i in range(len(senders)):
            sender, receiver = senders[i].item(), receivers[i].item()
            adj[sender].append(receiver)
            in_degree[receiver] += 1
        # Find root nodes (nodes with in-degree 0)
        queue = deque([i for i, deg in enumerate(in_degree) if deg == 0])
        if not queue:
            raise ValueError("Graph has cycles or no root node.")
        sorted_nodes = list()
        while queue:
            node = queue.popleft()
            sorted_nodes.append(node)
            for neighbor in adj[node]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)
        if len(sorted_nodes) != num_nodes:
            raise ValueError("Graph has cycles, topological sort not possible.")

        return sorted_nodes


# %%
