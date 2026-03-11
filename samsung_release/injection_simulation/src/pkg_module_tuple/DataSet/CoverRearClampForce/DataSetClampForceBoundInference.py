# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData import RawDataForClampForce

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatElementNodeCoord,
    FeatElementGeometry,
)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatGateWithVGC,
    FeatGateArea,
)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatNodeThickness
from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatProperties,
    FeatPropertiesWithPackHolding,
)
from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatNode2Gate

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import (
    FeatUniformTimeStamp,
    FeatGateElapsedTimeFromFillTime,
)

from injection_simulation.src.pkg_module_tuple.Features.CoverRearClampForce import FeatLastGate2Bound

# %%


class DataSetClampForceBoundInference(tp.NamedTuple):
    node_coordinates: Array[float, Shape["n_node, xyz"]]
    node_thickness: Array[float, Shape["n_node, 1"]]

    gate_coordinates: Array[float, Shape["n_gates,xy"]]
    gate_init_state: Array[int, Shape["n_gates, 1"]]
    gate_area: Array[float, Shape["n_gates, 1"]]
    gate_last2bound: Array[float, Shape["n_gates, bound_direction=3"]]
    gate_init_idx: Array[int, Shape["n_init_gates"]]

    node2gate_idx: Array[int, Shape["n_node,n_gates"]]

    properties: Array[float, Shape["1, n_prop = 9"]]

    # Time related features
    gate_times: Array[float, Shape["n_gates, n_ts, open/close=2"]] = None
    timestamp: Array[float, Shape["n_ts"]] = None

    @classmethod
    def from_sample_dir(
        cls, sample_dir: str, load_pack_holding: bool = False
    ) -> "DataSetClampForceBoundInference":

        pack_holding_csv_path = (
            sample_dir + "/pack_holding_control.csv" if load_pack_holding else None
        )

        raw_data = RawDataForClampForce.from_files(
            coordinates_csv=sample_dir + "/coordinates.csv",
            gates_csv=sample_dir + "/gates.csv",
            vgc_csv=sample_dir + "/valve_gate_controllers.csv",
            edges_csv=sample_dir + "/edges.csv",
            properties_csv=sample_dir + "/property.csv",
            runners_csv=sample_dir + "/runners.csv",
            filltime_csv=sample_dir + "/filltime.csv",
            pack_holding_csv=pack_holding_csv_path,
        )

        return cls.from_rawdata(raw_data=raw_data)

    @classmethod
    def from_sample_dir_and_predict_data(
        cls,
        sample_dir: str,
        filltime_df: pd.DataFrame,
        load_pack_holding: bool = False,
    ) -> "DataSetClampForceBoundInference":

        pack_holding_csv_path = (
            sample_dir + "/pack_holding_control.csv" if load_pack_holding else None
        )

        raw_data = RawDataForClampForce.from_files(
            coordinates_csv=sample_dir + "/coordinates.csv",
            gates_csv=sample_dir + "/gates.csv",
            vgc_csv=sample_dir + "/valve_gate_controllers.csv",
            edges_csv=sample_dir + "/edges.csv",
            properties_csv=sample_dir + "/property.csv",
            runners_csv=sample_dir + "/runners.csv",
            pack_holding_csv=pack_holding_csv_path,
            filltime_csv=None,
        )

        raw_data = raw_data._replace(filltime=filltime_df)

        return cls.from_rawdata(raw_data=raw_data)

    @classmethod
    def from_rawdata(
        cls, raw_data: RawDataForClampForce
    ) -> "DataSetClampForceBoundInference":

        feat_coord = FeatElementNodeCoord.from_rawdata(raw_data=raw_data)
        feat_geom = FeatElementGeometry.from_featdata(feat_data=feat_coord)
        feat_gates = FeatGateWithVGC.from_rawdata(raw_data=raw_data)
        feat_gates_area = FeatGateArea.from_array(
            element_area=feat_geom.element_area,
            element_coordinates=feat_coord.element_coordinates,
            gate_coordinates=feat_gates.coordinates,
        )
        feat_node_thick = FeatNodeThickness.from_array(
            node_coordinates=feat_coord.node_coordinates,
            element_normal=feat_geom.element_normal,
            element_index=feat_coord.element_index,
        )

        if hasattr(raw_data, "pack_holding") and raw_data.pack_holding is not None:
            feat_prop = FeatPropertiesWithPackHolding.from_rawdata(raw_data=raw_data)
        else:
            feat_prop = FeatProperties.from_rawdata(raw_data=raw_data)

        gate_init_idx = np.where(feat_gates.init_state == 1)[0]

        # Shoold I create it as a separate features ?
        node_index_surface = feat_node_thick.node_index_s1
        node_coordinates = feat_coord.node_coordinates[node_index_surface]

        feat_node2gate = FeatNode2Gate.from_array(
            node_coordinates=node_coordinates, gates_coordinates=feat_gates.coordinates
        )

        # Time data/sampling
        feat_timestamp = FeatUniformTimeStamp.from_arguments(
            time_max=10.0, time_min=0.01, n_ts=100
        )

        feat_gates_times = FeatGateElapsedTimeFromFillTime.from_array(
            trigger_node_index=feat_gates.trigger_node_index,
            gates_delay=feat_gates.delay,
            gates_open_close_time=feat_gates.open_close_time,
            filltime=raw_data.filltime,
            timestamp=feat_timestamp.timestamp,
        )

        # Gate -> Bound distance information
        feat_lastgates2bound = FeatLastGate2Bound.from_array(
            node_coordinates=node_coordinates,
            node2gate_idx=feat_node2gate.node2gate_idx,
            gates_coordinates=feat_gates.coordinates,
            gates_times=feat_gates_times.gates_times,
        )

        # Quick scaling
        node_thickness = feat_node_thick.node_thickness[:, None] * 1e3
        gate_area = feat_gates_area.area * 10

        return cls(
            node_coordinates=node_coordinates,
            node_thickness=node_thickness,
            gate_coordinates=feat_gates.coordinates[..., :2],  # 2D coord
            gate_init_state=feat_gates.init_state[..., None],
            gate_area=gate_area,
            gate_times=feat_gates_times.gates_times,
            gate_last2bound=feat_lastgates2bound.last_gates_dist2bound,
            gate_init_idx=gate_init_idx,
            node2gate_idx=feat_node2gate.node2gate_idx,
            properties=feat_prop.properties,
            timestamp=feat_timestamp.timestamp,
        )
