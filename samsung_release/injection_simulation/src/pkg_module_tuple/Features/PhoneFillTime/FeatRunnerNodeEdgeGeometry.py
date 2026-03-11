# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class FeatRunnerNodeEdgeGeometryInput(tp.NamedTuple):

    element_1d_geometry: pd.DataFrame
    runner_raw_idx: Array[int,Shape['n_runner']]

    runner_senders: Array[int, Shape['n_runner_edge']]
    runner_receivers: Array[int,Shape['n_runner_edge']]
    runner_edge_dist:Array[float,Shape['n_runner_edge']]

#%%
class FeatRunnerNodeEdgeGeometry(tp.NamedTuple):

    node_features: Array[float, Shape['n_runners, n_features']]
    edge_features: Array[float, Shape['n_runner_edge, n_features']]

    @classmethod
    def from_array(cls,
                element_1d_geometry: pd.DataFrame,
                runner_raw_idx: Array[int,Shape['n_runner']],
                runner_senders: Array[int, Shape['n_runner_edge']],
                runner_receivers: Array[int,Shape['n_runner_edge']],
                runner_edge_dist:Array[float,Shape['n_runner_edge']],
    ) -> "FeatRunnerNodeEdgeGeometry":
        
        return cls.from_feat(
            FeatRunnerNodeEdgeGeometryInput(
                element_1d_geometry=element_1d_geometry,
                runner_raw_idx=runner_raw_idx,
                runner_senders=runner_senders,
                runner_receivers=runner_receivers,
                runner_edge_dist=runner_edge_dist
            )
        )

    @classmethod
    def from_feat(
        cls,
        feat_data: FeatRunnerNodeEdgeGeometryInput
    ) -> "FeatRunnerNodeEdgeGeometry":

        element_1d_geometry: pd.DataFrame = feat_data.element_1d_geometry
        runner_raw_idx = feat_data.runner_raw_idx

        # NODE processsing
        node_features_df = cls._get_node_geometry(element_1d_geometry=element_1d_geometry,
                                                scaling=True)
        node_features = node_features_df.loc[runner_raw_idx].values

        # EDGE processing
        edge_features = cls._get_edge_geometry(
            node_features=node_features,
            senders=feat_data.runner_senders,
            receivers=feat_data.runner_receivers,
            edge_dist=feat_data.runner_edge_dist,
            scale_factor=1e-8
        )

        edge_features = np.concatenate([feat_data.runner_edge_dist[:,None],
                                        edge_features,
                                        ],axis=-1)

        return cls(
            node_features = node_features,
            edge_features = edge_features
        )
    
    @classmethod
    def _get_node_geometry(cls,
                        element_1d_geometry: pd.DataFrame,
                        scaling: bool=True) -> pd.DataFrame:

        # Could be also done wiht np.reshape. Just want to be sure, the perimeter,surface,diamter are correctly assigned
        node_features = pd.DataFrame(data=np.concatenate([
            element_1d_geometry[['StartPerimeter','StartSurface','StartHydroDiameter']].values,
            element_1d_geometry[['EndPerimeter','EndSurface','EndHydroDiameter']].values,
            ]),
            columns=['Perimeter','Surface','HydroDiameter'],
            index=pd.concat([element_1d_geometry['Node1'],element_1d_geometry['Node2']],axis=0))

        if scaling:
            scale_factor = np.array([1e2,1e5,1e2])
            node_features = node_features * scale_factor

        node_features = node_features[~node_features.index.duplicated(keep='first')]

        return node_features
    
    @classmethod
    def _get_edge_geometry(cls,
                        node_features: Array[float,Shape['n_runner, n_feat=3']],
                        senders: Array[int, Shape['n_runner_edge']],
                        receivers: Array[int, Shape['n_runner_edge']],
                        edge_dist: Array[float,Shape['n_runner_edge']],
                        scale_factor:float = 1e-8,
                        ) -> Array[float,Shape['n_runner_edge,n_feat=3']]:

        """Create Ratio features between sender nodes and receivers node

            Perimeter Ratio, Surface Ratio, Hydraulic Resisatance, Flow Fraction

            Flow Fraction: for each sending-node: flow(receivers) / flow_sum_of_all_receivers
        """
        # Ratio information

        node_features_senders = node_features[senders]
        node_features_receivers = node_features[receivers]
        n_node = len(node_features)

        perimeter_ratio = node_features_senders[:,0] / node_features_receivers[:,0]
        surface_ratio = node_features_senders[:,1] / node_features_receivers[:,1]

        # Hydraulic resistance
        hydraulic_resistance = 0.5*(np.power(1/node_features_senders[:,2],4) + np.power(1/node_features_receivers[:,2],4)) * edge_dist * scale_factor

        # Flow Fraction
        node_perimeter_senders = node_features_receivers[:,0]
        node_surface_receivers = node_features_receivers[:,1]

        flow_receivers = node_surface_receivers**2 / (node_perimeter_senders * edge_dist)

        flow_sum = snp.segment_sum(data=flow_receivers,
                                    segment_ids=senders,
                                    num_segments=n_node)
        flow_sum = flow_sum[senders]

        flow_fraction = np.divide(flow_receivers, flow_sum, where=flow_sum!=0,out=np.zeros_like(flow_receivers))

        return np.stack([
            perimeter_ratio,
            surface_ratio,
            hydraulic_resistance,
            flow_fraction
        ],axis=-1)