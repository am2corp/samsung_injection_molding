#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData.CoverRearFillTime.RawDataForFillTime import RawDataForFillTime

from injection_simulation.src.pkg_module_tuple.Features.CoverRearFillTime.FeatSendersReceivers import FeatSendersReceivers

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatElementNodeCoord, 
    FeatElementGeometry)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearFillTime.FeatValves import FeatValves
from injection_simulation.src.pkg_module_tuple.Features.CoverRearFillTime.FeatNodeValveDist import FeatNodeValveDist2D
from injection_simulation.src.pkg_module_tuple.Features.CoverRearFillTime.FeatFillTimeBinary import FeatFillTimeBinary

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatNodeThickness
from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatProperties


#%%

class DataSetCoverRearFillTime(tp.NamedTuple):

    # Node features
    node_coordinates: Array[float,Shape['n_node, xyz']]
    node_thickness: Array[float,Shape['n_node, 1']]
    node2valve_dist: Array[float,Shape['n_node, 1']]

    # Edeg realted 
    edge_features: Array[float,Shape['n_edge, dim_feat']]
    node_senders: Array[int,Shape['n_edge']]
    node_receivers: Array[int,Shape['n_edge']]

    # Valve related features
    valve_trigger_coord: Array[float,Shape['n_valve, xyz']]
    valve_trigger_node_id: Array[int,Shape['n_valve']]
    valve_close_time: Array[float,Shape['n_valve']]
    valve_delay_time: Array[float,Shape['n_valve']]
    valve_init_state: Array[int,Shape['n_valves']]
    valve_gate_coordinates: tp.List[Array[float,Shape['n_valve, xyz']]] # (n_valve) size list

    # Properties
    properties: Array[float,Shape['1, n_prop = 9']]

    # Target
    filltime: Array[float,Shape['n_node, 1']] = None
    filltime_binary: Array[int,Shape['n_node, n_times']] = None
    timeline: Array[float,Shape['n_times']] = None

    @classmethod
    def from_sample_dir(cls,
                        sample_dir: str) -> 'DataSetCoverRearFillTime':

        raw_data = RawDataForFillTime.from_files(
                coordinates_csv=sample_dir + '/coordinates.csv',
                gates_csv=sample_dir + '/gates.csv',
                vgc_csv=sample_dir +'/valve_gate_controllers.csv',
                edges_csv = sample_dir+'/edges.csv',
                properties_csv=sample_dir+'/property.csv',
                runners_csv=sample_dir+'/runners.csv',
                filltime_csv=sample_dir+'/filltime.csv',
            )

        return cls.from_rawdata(raw_data=raw_data)       

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForFillTime) -> 'DataSetCoverRearFillTime':

        feat_coord = FeatElementNodeCoord.from_rawdata(raw_data=raw_data)

        feat_geom = FeatElementGeometry.from_featdata(feat_data=feat_coord)
        feat_node_thick = FeatNodeThickness.from_array(node_coordinates=feat_coord.node_coordinates,
                                                        element_normal=feat_geom.element_normal,
                                                        element_index=feat_coord.element_index)
        
        feat_valves = FeatValves.from_rawdata(raw_data=raw_data)

        feat_prop = FeatProperties.from_rawdata(raw_data=raw_data)

        # Shoold I create it as a separate features ?
        node_index_surface = feat_node_thick.node_index_s1
        node_coordinates = feat_coord.node_coordinates[node_index_surface]
        node_raw_index = feat_coord.node_raw_index[node_index_surface]

        _trigger_node_dist = np.linalg.norm(feat_valves.valve_trigger_coord[:,None] - node_coordinates[None],axis=-1)
        valve_trigger_node_id = np.argmin(_trigger_node_dist,axis=1)
        valve_trigger_node_id[np.isnan(feat_valves.valve_trigger_coord).any(1)] = -1

        feat_edges = FeatSendersReceivers.from_array(
            element_index=feat_coord.element_index,
            node_index_to_keep=node_index_surface,
            node_coordinates=node_coordinates
        )

        node2valve_dist = FeatNodeValveDist2D.from_array(
            node_coordinates=node_coordinates,
            valve_gate_coordinates=feat_valves.valve_gate_coordinates
        )

        filltime = None
        filltime_binary = None
        timeline = None
        if not raw_data.filltime is None:
            feat_filltime = FeatFillTimeBinary.from_array(filltime_df=raw_data.filltime,
                                        node_raw_idx=node_raw_index)

            filltime = feat_filltime.filltime
            filltime_binary = feat_filltime.filltime_binary.cumsum(axis=-1)
            timeline = feat_filltime.timeline

        # Quick scaling
        node_thickness = feat_node_thick.node_thickness[:,None] * 1e3

        return cls(
            node_coordinates=node_coordinates,
            node_thickness=node_thickness,
            node2valve_dist=node2valve_dist.node2valve_dist,

            node_senders = feat_edges.senders,
            node_receivers = feat_edges.receivers,
            edge_features = feat_edges.edge_vector,

            valve_trigger_coord = feat_valves.valve_trigger_coord,
            valve_trigger_node_id=valve_trigger_node_id,
            valve_close_time = feat_valves.valve_close_time,
            valve_delay_time = feat_valves.valve_delay_time,
            valve_gate_coordinates = feat_valves.valve_gate_coordinates,
            valve_init_state = feat_valves.valve_init_state,

            properties=feat_prop.properties,

            filltime_binary = filltime_binary,
            filltime = filltime,
            timeline = timeline,
        )
# %%
