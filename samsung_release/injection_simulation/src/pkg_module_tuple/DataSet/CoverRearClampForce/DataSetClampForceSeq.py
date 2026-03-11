#%%
import typing as tp

import numpy as np
import pandas as pd

import xgboost as xgb # Trigger filltime for inference

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData import RawDataForClampForce

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatElementNodeCoord, 
    FeatElementGeometry)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatGateWithVGC, 
    FeatGateArea)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatNodeThickness
from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatPropertiesWithPackHolding
from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatNode2Gate

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatUniformTimeStamp,
    FeatGateElapsedTimeFromFillTime
    )

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatLastGate2Bound

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatClampForceQuantized

from injection_simulation.src.pkg_module_tuple.DataSet.CoverRearClampForce.DataSetValveTrigger import DataSetValveTrigger

#%%

class DataSetClampForceSeq(tp.NamedTuple):
    node_coordinates: Array[float,Shape['n_node, xyz']]
    node_thickness: Array[float,Shape['n_node, 1']]

    gate_coordinates: Array[float,Shape['n_gates,xy']]
    gate_init_state: Array[int,Shape['n_gates, 1']]
    gate_area:Array[float,Shape['n_gates, 1']]
    gate_last2bound: Array[float,Shape['n_gates, bound_direction=3']]
    gate_init_idx: Array[int,Shape['n_init_gates']]

    node2gate_idx: Array[int,Shape['n_node,n_gates']]

    properties: Array[float,Shape['1, n_prop = 9']]

    # Time related features
    gate_times: Array[float,Shape['n_gates, n_ts, open/close=2']]
    timestamp: Array[float,Shape['n_ts']]

    # Target data
    clampforce_seq: Array[float,Shape['n_ts, 1']] = None
    clampforce_raw: Array[float,Shape['n_times, time/value=2']] = None
    clampforce_is_trainable: Array[int,Shape['n_ts']] = None

    TIME_MAX = 10.
    TIME_MIN = 0.1
    N_TS = 100

    @classmethod
    def from_sample_dir(cls,
                        sample_dir: str,
                        load_clampforce:bool = True) -> 'DataSetClampForceSeq':

        clampforce_csv = sample_dir + '/clampforce.csv' if load_clampforce else None

        raw_data = RawDataForClampForce.from_files(
                coordinates_csv=sample_dir + '/coordinates.csv',
                gates_csv=sample_dir + '/gates.csv',
                vgc_csv=sample_dir +'/valve_gate_controllers.csv',
                edges_csv = sample_dir+'/edges.csv',
                properties_csv=sample_dir+'/property.csv',
                runners_csv=sample_dir+'/runners.csv',
                filltime_csv=sample_dir+'/filltime.csv',
                pack_holding_csv=sample_dir+'/pack_holding_control.csv',
                clampforce_csv=clampforce_csv
            )

        return cls.from_rawdata(raw_data=raw_data)

    @classmethod
    def from_sample_dir_and_predict_data(cls,
                                        sample_dir: str,
                                        filltime_df: pd.DataFrame,
                                        load_clampforce:bool = True) -> 'DataSetClampForceSeq':
        
        clampforce_csv = sample_dir + '/clampforce.csv' if load_clampforce else None

        raw_data = RawDataForClampForce.from_files(
                coordinates_csv=sample_dir + '/coordinates.csv',
                gates_csv=sample_dir + '/gates.csv',
                vgc_csv=sample_dir +'/valve_gate_controllers.csv',
                edges_csv = sample_dir+'/edges.csv',
                properties_csv=sample_dir+'/property.csv',
                runners_csv=sample_dir+'/runners.csv',
                pack_holding_csv=sample_dir+'/pack_holding_control.csv',
                clampforce_csv=clampforce_csv,
                filltime_csv=None
            )
        
        raw_data = raw_data._replace(filltime=filltime_df)

        return cls.from_rawdata(raw_data=raw_data)

    @classmethod
    def preprocess_trigger_ft(cls,
                            valve_data: DataSetValveTrigger,
                            xgb_params_json:str) -> pd.DataFrame:
        
        xgb_model = xgb.XGBRegressor()
        xgb_model.load_model(xgb_params_json)
        trigger_ft_predict = xgb_model.predict(valve_data.trigger_features)
        trigger_ft_predict = pd.DataFrame(data=trigger_ft_predict,index=valve_data.trigger_features.index)
        trigger_ft_predict.index.name = 'NodeIndex'

        return trigger_ft_predict

    @classmethod
    def from_sample_dir_with_xgb_trigger(cls,
                                        sample_dir:str,
                                        xgb_params_json:str,
                                        load_clampforce:bool = True) -> 'DataSetClampForceSeq':
        
        valve_data = DataSetValveTrigger.from_sample_dir(sample_dir)
        trigger_ft_predict = cls.preprocess_trigger_ft(valve_data=valve_data,xgb_params_json=xgb_params_json)

        return cls.from_sample_dir_and_predict_data(sample_dir=sample_dir,
                                                            filltime_df=trigger_ft_predict,
                                                            load_clampforce=load_clampforce)

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForClampForce) -> 'DataSetClampForceSeq':

        feat_coord = FeatElementNodeCoord.from_rawdata(raw_data=raw_data)
        feat_geom = FeatElementGeometry.from_featdata(feat_data=feat_coord)
        feat_gates = FeatGateWithVGC.from_rawdata(raw_data=raw_data)
        feat_gates_area = FeatGateArea.from_array(element_area=feat_geom.element_area,
                                                element_coordinates=feat_coord.element_coordinates,
                                                gate_coordinates=feat_gates.coordinates)
        feat_node_thick = FeatNodeThickness.from_array(node_coordinates=feat_coord.node_coordinates,
                                                        element_normal=feat_geom.element_normal,
                                                        element_index=feat_coord.element_index)
        feat_prop = FeatPropertiesWithPackHolding.from_rawdata(raw_data=raw_data)

        gate_init_idx = np.where(feat_gates.init_state==1)[0]

        # Shoold I create it as a separate features ?
        node_index_surface = feat_node_thick.node_index_s1
        node_coordinates = feat_coord.node_coordinates[node_index_surface]

        feat_node2gate = FeatNode2Gate.from_array(node_coordinates=node_coordinates,
                                                gates_coordinates=feat_gates.coordinates)
        
        # Time data/sampling
        feat_timestamp = FeatUniformTimeStamp.from_arguments(
            time_max=cls.TIME_MAX,
            time_min=cls.TIME_MIN,
            n_ts=cls.N_TS
        )

        feat_gates_times = FeatGateElapsedTimeFromFillTime.from_array(
            trigger_node_index=feat_gates.trigger_node_index,
            gates_delay=feat_gates.delay,
            gates_open_close_time=feat_gates.open_close_time,
            filltime=raw_data.filltime,
            timestamp=feat_timestamp.timestamp
        )

        # Gate -> Bound distance information
        feat_lastgates2bound = FeatLastGate2Bound.from_array(
            node_coordinates=node_coordinates,
            node2gate_idx=feat_node2gate.node2gate_idx,
            gates_coordinates=feat_gates.coordinates,
            gates_times=feat_gates_times.gates_times
        )

        # Quick scaling
        node_thickness = feat_node_thick.node_thickness[:,None] * 1e3
        gate_area = feat_gates_area.area * 10

        feat_clampforce = None
        if raw_data.clampforce is not None:
            feat_clampforce = FeatClampForceQuantized.from_array(
                clampforce=raw_data.clampforce,
                timestamp=feat_timestamp.timestamp,
                time_max=cls.TIME_MAX
            )

        return cls(
            node_coordinates=node_coordinates,
            node_thickness=node_thickness,

            gate_coordinates=feat_gates.coordinates[...,:2],  #2D coord
            gate_init_state=feat_gates.init_state[...,None].astype(float),
            gate_area=gate_area,
            gate_times=feat_gates_times.gates_times,
            gate_last2bound=feat_lastgates2bound.last_gates_dist2bound,
            gate_init_idx=gate_init_idx,

            node2gate_idx = feat_node2gate.node2gate_idx,

            properties=feat_prop.properties,

            timestamp=feat_timestamp.timestamp,

            clampforce_seq=feat_clampforce.clampforce_quant if feat_clampforce is not None else None,
            clampforce_raw=feat_clampforce.clampforce_raw if feat_clampforce is not None else None,
            clampforce_is_trainable=feat_clampforce.is_trainable_ts if feat_clampforce is not None else None
        )