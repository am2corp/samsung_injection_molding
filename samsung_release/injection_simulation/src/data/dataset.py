# %% ----------------------------------------
import typing as tp
import numpy as np
import pandas as pd
from glob import glob
from injection_simulation.src import ij_types as ijt
# %% ----------------------------------------
class GetTrigger(tp.NamedTuple):
    triangle: ijt.Array[ijt.Shape["elem_iloc_idx triangle_node_iloc_indices(=3)"]]
    kv_table: ijt.Array[ijt.Shape["node_idx loc_iloc_idx_pair(=2)"]]

    def __call__(self, trigger_node_idx: int) -> ijt.Array[ijt.Shape["trigger_elem_iloc_idx"]]:
        if trigger_node_idx < 0:
            return np.array([np.nan])
        trigger_node_iloc_idx = pd.DataFrame(self.kv_table).set_index(0).loc[trigger_node_idx].iloc[0]
        trigger_elem_iloc_idx = np.where(self.triangle == trigger_node_iloc_idx)[0]
        return trigger_elem_iloc_idx

class OpenCloseMask(tp.NamedTuple):
    op: ijt.Array[int, ijt.Shape["gate_idx, time"]]
    cl: ijt.Array[int, ijt.Shape["gate_idx, time"]]
    gate_names: ijt.Series[str, ijt.Shape["gate_idx"]]
    trigger_slice_dict: tp.Dict[str, slice]

    def get_oc_only(self) -> ijt.Array[int, ijt.Shape["time gate_idx 1"]]:
        return (self.op - self.cl).T[..., np.newaxis]

    def check(
        self,
        time_step_idx: int,
        temperature: ijt.Array[ijt.Shape["elem_idx"]],
        threshold: float
    ) -> ijt.Array[int, ijt.Shape["1 gate_idx 1"]]:
        mask_tr = self._get_trigger_mask(temperature, threshold)
        return self._calc_mask(mask_tr, time_step_idx)[np.newaxis, :, np.newaxis]

    def _check_trigger_state(
        self, 
        temperature: ijt.Array[ijt.Shape["elem_idx"]],
        trigger_slice: slice,
        threshold: float
    ) -> bool:
        temp_arr = np.concatenate([
            np.array([-1]),
            temperature[trigger_slice]
        ])
        return temp_arr.max() > threshold

    def _get_trigger_mask(
        self,
        temperature: ijt.Array[ijt.Shape["elem_idx"]],
        threshold: float
    ) -> ijt.Array[int, ijt.Shape["gate_idx"]]:
        df_trigger: ijt.DataFrame[bool, ijt.Shape["row : gate_group, col : check"]] 
        df_trigger = pd.DataFrame({
            k : [self._check_trigger_state(temperature, sl, threshold)]
            for k, sl in self.trigger_slice_dict.items()
        }, index=["check"]).T
        df_trigger = df_trigger.loc[self.gate_names]
        df_trigger.index = self.gate_names.index
        mask_tr = df_trigger.values.astype(int)[:,0]
        return mask_tr

    def _calc_mask(
        self,
        mask_tr: ijt.Array[int, ijt.Shape["gate_idx"]],
        time_step_idx: int
    ) -> ijt.Array[int, ijt.Shape["gate_idx"]]:
        return np.logical_or(mask_tr, self.op[:, time_step_idx]).astype(int) - self.cl[:, time_step_idx]

class _DataProcessor(tp.NamedTuple):
    sample_path: str
    use_elem_idx: bool 

    def get_open_close_mask(
        self, 
        full_oc_time_table: ijt.DataFrame[ijt.Shape['row: gate_group, col: time']], 
        gates: ijt.DataFrame[ijt.Shape['row: gate_idx, col: gate_op']],
        trigger_slice_dict: tp.Dict[str,slice]
    ) -> OpenCloseMask:
        df_mask_base = full_oc_time_table.sort_index(axis=1)
        series_gate_names = gates["ValveGateController"]
        arr_mask_name_match = np.isin(series_gate_names, df_mask_base.index)
        series_gate_names = series_gate_names[arr_mask_name_match]
        df_mask_base = df_mask_base.loc[series_gate_names]
        df_mask_base.index = series_gate_names.index
        
        arr_mask_openat = (df_mask_base == 1).cumsum(axis=1).values
        arr_mask_closeat = (df_mask_base == -1).cumsum(axis=1).values

        return OpenCloseMask(
            op=arr_mask_openat, 
            cl=arr_mask_closeat,
            gate_names=series_gate_names,
            trigger_slice_dict=trigger_slice_dict
        )

    def resorted_idx_for_trigger(
        self, 
        controller: ijt.DataFrame[ijt.Shape['row: gate_group, col: control_op']], 
        position: ijt.DataFrame[ijt.Shape["row: elem_idx, col: xyz"]]
    ) -> tp.Tuple[tp.Dict[str,slice], ijt.Array[int, ijt.Shape["elem_iloc_idx"]]]:
        n = 0
        t = np.array([],dtype=int)
        slice_dict = dict()
        for i, a in enumerate(controller["TriggerElemIlocIdx"]):
            if np.isnan(a[0]):
                slice_dict[controller.index[i]] = slice(0)
                continue
            s = slice(n,n+a.shape[0])
            n += a.shape[0]
            t = np.concatenate([t,a])
            slice_dict[controller.index[i]] = s
        
        new_iloc_idx_arr = np.concatenate([t, np.setdiff1d(np.arange(position.shape[0]), t)])
        return slice_dict, new_iloc_idx_arr

    def read_temperature_csv(self) -> ijt.DataFrame[ijt.Shape['row: elem_idx, col: time']]:
        df_temperature = pd.read_csv(
            f"{self.sample_path}/temperature.csv",
            index_col=1
        ).pivot_table(
            values = 'Value', 
            columns= 'Time',
            index = 'NodeIndex'
        )
        
        df_temperature.columns = df_temperature.columns.values.round(3)
        df_temperature.index = df_temperature.index.str.replace("N","").astype(int)
        df_temperature = df_temperature.loc[:,~df_temperature.columns.duplicated()].copy() # Rounding might produce duplicated column
        
        return df_temperature

    def read_filltime_csv(
        self,
        df_triangle: tp.Optional[ijt.DataFrame[ijt.Shape["row: elem_idx | col: triangle_node_indices(=3)"]]] = None
    ) -> ijt.DataFrame[ijt.Shape['row: elem_idx, col: time']]:
        df_time = pd.read_csv(
            f"{self.sample_path}/filltime.csv",
            index_col=0
        )
        df_time.index = df_time.index.str.replace("N","").astype(int)

        if self.use_elem_idx:
            element_index = df_triangle.index
            # shape : (N, 2) | cols = ["Node_index", "arr_index"]
            kv_table = np.vstack([df_time.index, np.arange(df_time.shape[0])]).T
            triangle = self.replace_idx(df_triangle.values, kv_table)
            triangle_time = df_time.values[triangle].mean(axis=1)
            df_elem_time = pd.DataFrame(
                data=triangle_time, 
                index=element_index, 
                columns=["Value"]
            )
            return df_elem_time
        else:
            return df_time

    def read_position_csv(
        self
    ) -> tp.Tuple[
        ijt.DataFrame[ijt.Shape["row: elem_idx, col: xyz"]], 
        tp.Optional[ijt.Array[ijt.Shape["elem_iloc_idx triangle_node_iloc_indices(=3)"]]], 
        tp.Optional[ijt.Array[ijt.Shape["node_idx 2"]]],
        ijt.DataFrame[ijt.Shape["row: elem_idx | col: triangle_node_indices(=3)"]]
    ]:
        # First reset position index to avoid empty nodes
        # indx = "Node index", cols = ["X", "Y", "Z"]
        coord = pd.read_csv(f"{self.sample_path}/coordinates.csv", index_col=0).sort_index()
        xyz = ["X", "Y", "Z"]
        if glob(f"{self.sample_path}/runners.csv"):
            df_runner = pd.read_csv(f"{self.sample_path}/runners.csv")
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(coord.index, df_runner.index)
            coord = coord.loc[isnot_ruuner]

        if self.use_elem_idx:
            # shape : (N, 2) | cols = ["Node_index", "arr_index"]
            kv_table = np.vstack([coord.index, np.arange(coord.shape[0])]).T
            # print(f"{kv_table.shape=} | {kv_table.flags["F_CONTIGUOUS"]=}")

            # Load triangle and keep only elements having 3 nodes
            df_triangle = pd.read_csv(f"{self.sample_path}/edges.csv", index_col=0).sort_index()

            # index = "Element index" | cols = ["Node1 idx", "Node2 idx", "Node3 idx"]
            df_triangle = df_triangle.iloc[:,:3]
            # all Node idx of Triagnle `is_in` Node idx of Coord. shape : (N,)
            available_tri = np.isin(df_triangle.values, coord.index).all(axis=1)
            df_triangle = df_triangle.loc[available_tri,:] # (N,3)
            element_index = df_triangle.index

            # Replace Node idx to arr_idx
            # print(f"before replace_idx | {df_triangle.values.shape=} {kv_table.shape=}")
            triangle = self.replace_idx(df_triangle.values, kv_table)
            # print("done replace_idx")


            triangle_pos = coord.loc[:, xyz].values[triangle].mean(axis=1)

            df_elem_pos = pd.DataFrame(
                data=triangle_pos, 
                index=element_index, 
                columns=xyz
            )
        else:
            df_elem_pos = coord.loc[:,xyz]
            triangle = None
            kv_table = None
            df_triangle = None

        return df_elem_pos, triangle, kv_table, df_triangle

    def replace_idx(
        self, 
        node_idx_arr: ijt.Array[ijt.Shape["elem_idx triangle_node_idx"]], 
        kv_table: ijt.Array[ijt.Shape["node_idx 2"]]
    ) -> ijt.Array[ijt.Shape["elem_iloc_idx triangle_node_iloc_indices(=3)"]]:
        shape = node_idx_arr.shape
        new_vals = node_idx_arr.flatten()
        for k, v in kv_table:
            new_vals[new_vals==k] = v

        return new_vals.reshape(shape)

    def adjust_target_with_pos(
        self, 
        target: ijt.DataFrame[ijt.Shape['row: elem_idx, col: target_cols']],
        position: ijt.DataFrame[ijt.Shape['row: elem_idx, col: xyz']],
    ) -> ijt.DataFrame[ijt.Shape['row: elem_idx, col: target_cols']]:        
        target = target[np.isin(target.index, position.index)]
        add_index = np.setdiff1d(position.index, target.index)
        add_temp = pd.DataFrame(
            data=np.nan * np.ones(shape=(len(add_index), target.shape[1])),
            columns = target.columns,
            index = add_index
        )
        target = pd.concat([target,add_temp]).sort_index()
        return target

    def read_valve_gate_csv(self, valve_value: float) -> ijt.DataFrame[ijt.Shape["row: gate_idx, col: gate_op"]]:
        valves = pd.read_csv(f"{self.sample_path}/valve_gate_controllers.csv")
        gates = pd.read_csv(f"{self.sample_path}/gates.csv", dtype={'ValveGateController':'O'})

        gates = gates.drop_duplicates('NodeId')
        gates.loc[:,["X","Y","Z"]] = gates.loc[:,["X","Y","Z"]].round(4)
        gates = gates.sort_values(by = ['Z']).groupby(by=['X','Y']).first().reset_index().drop(columns=['Name'])
        # if gates.ValveGateController.dtype == float
        gates.ValveGateController = gates.ValveGateController.astype(str)

        valves.Name = valves.Name.astype(str)
        
        if ((valves.shape[0] == 1) & (gates.ValveGateController.str.lower() == 'none').all()):
            gates.ValveGateController = valves.Name[0]

        if (gates.ValveGateController == 'None').any():
            is_default = np.isin(valves.Name,gates.ValveGateController,invert=True)
            if (is_default.sum() == 1):
                valves.loc[is_default,'Name'] = 'default'
                gates.loc[gates.ValveGateController == 'None',"ValveGateController"] = 'default'

        gates = gates.merge(valves,how='left', left_on='ValveGateController',right_on='Name').drop(columns=['Name','Type','VelocityVsDistanceIncrement','DistanceIncrement','Velocity','PinStroke','PinNominalDiameter','DelayTime'])
        gates.set_index(keys='NodeId',inplace=True)
        gates.sort_index(inplace=True)

        gates.loc[:,"valve_value"] = valve_value

        return gates

    def read_gate_controller_csv(
        self
    ) -> tp.Tuple[
        ijt.DataFrame[ijt.Shape["row: gate_group, col: control_op"]], 
        ijt.DataFrame[ijt.Shape["row: gate_group, col: open_close_time"]]
    ]:
        controller: ijt.DataFrame[ijt.Shape["row: gate_group, col: control_op"]] = pd.read_csv(f"{self.sample_path}/valve_gate_controllers.csv")
        controller = controller.loc[:,["Name","Trigger","AtNodeNo","OpenAt","CloseAt"]]
        controller.loc[:,"OpenAt"] = controller.loc[:,"OpenAt"].map(lambda x:float(x.replace("s",""))).astype(float)
        controller.loc[:,"CloseAt"] = controller.loc[:,"CloseAt"].map(lambda x:float(x.replace("s",""))).astype(float)

        oc_time = np.unique(np.concatenate([
            controller.OpenAt.values,
            controller.CloseAt.values
        ]))

        oc_time_table = controller.loc[:,["Name"]]

        for t in oc_time:
            oc_time_table.loc[:,t] = (controller.OpenAt == t).astype(int)
            oc_time_table.loc[:,t] = oc_time_table.loc[:,t] - (controller.CloseAt == t).astype(int)

        return controller.set_index("Name"), oc_time_table.set_index("Name")

class BatchData(tp.NamedTuple):
    node_position: ijt.Array[ijt.Shape["1 elem_idx 3"]]
    init_node_value: ijt.Array[ijt.Shape["1 elem_idx 1"]]
    valve_position: ijt.Array[ijt.Shape["1 gate_idx 3"]]
    valve_value: ijt.Array[ijt.Shape["1 gate_idx 1"]]
    valve_masker: OpenCloseMask
    ts: ijt.Array[float, ijt.Shape["time"]]
    temperature_scale: float 
    gt_temperature: ijt.Array[float, ijt.Shape["1 elem_idx time"]]
    is_added_time: ijt.Array[bool, ijt.Shape["time"]]
    gt_filltime: ijt.Array[float, ijt.Shape["1 elem_idx 1"]] = None
    

class SampleData(tp.NamedTuple):
    position: ijt.DataFrame[ijt.Shape["row: elem_idx, col: xyz"]]
    gates: ijt.DataFrame[ijt.Shape["row: gate_idx, col: gate_op"]]
    ts: ijt.Array[float, ijt.Shape["time"]]
    is_oc_time: ijt.Array[bool, ijt.Shape["time"]]
    is_added_time: ijt.Array[bool, ijt.Shape["time"]]
    controller: ijt.DataFrame[ijt.Shape['row: gate_group, col: control_op']]
    oc_time_table: ijt.DataFrame[ijt.Shape['row: gate_group, col: open_close_time']]
    trigger_slice: tp.Dict[str, slice]
    oc_mask: OpenCloseMask
    temperature: tp.Optional[ijt.DataFrame[ijt.Shape["row: elem_idx, col: time"]]]
    filltime: tp.Optional[ijt.Series[ijt.Shape["elem_idx"]]]
    df_triangle: ijt.DataFrame[ijt.Shape["row: elem_idx | col: triangle_node_indices(=3)"]]
    name: str

    @classmethod
    def load_position(cls, sample_path: str, use_elem_idx: bool):
        proc = _DataProcessor(sample_path=sample_path, use_elem_idx=use_elem_idx)
        position, triangle, kv_table, df_triangle = proc.read_position_csv()
        return position

    @classmethod
    def _from_path_and_time_step(
        cls, 
        sample_path:str, 
        time_step: ijt.Array[float, ijt.Shape["time_step"]],
        valve_value: float,
        use_elem_idx: bool = True
    ):
        proc = _DataProcessor(sample_path=sample_path, use_elem_idx=use_elem_idx)
        
        name = sample_path.split("/")[-1]
        position, triangle, kv_table, df_triangle = proc.read_position_csv()
        gates = proc.read_valve_gate_csv(valve_value=valve_value)
        controller, oc_time_table = proc.read_gate_controller_csv()
        if use_elem_idx:
            controller["TriggerElemIlocIdx"] = controller["AtNodeNo"].map(GetTrigger(triangle, kv_table))
        else:
            controller["TriggerElemIlocIdx"] = controller["AtNodeNo"].map(lambda x: np.array([x]))

        max_time = np.max(time_step)
        oc_time = oc_time_table.columns.values.astype(float)
        oc_time_mask = oc_time_table.columns.values[oc_time <= max_time]
        oc_time_table = oc_time_table.loc[:,oc_time_mask]
        oc_time = oc_time_table.columns.values.astype(float)

        col_add_ts = np.setdiff1d(time_step, oc_time)
        full_oc_time_table: ijt.DataFrame[ijt.Shape['row: gate_group, col: time']]
        full_oc_time_table = oc_time_table.copy()
        full_oc_time_table.loc[:, col_add_ts] = 0
        full_oc_time_table = full_oc_time_table.sort_index(axis=1)
        ts = full_oc_time_table.columns.values.astype(float)
        is_oc_time = np.isin(ts, oc_time)

        added_ts = np.setdiff1d(ts, time_step)
        is_added_ts = np.isin(ts, added_ts)

        slice_dict, iloc_idx_arr = proc.resorted_idx_for_trigger(controller, position)

        oc_mask = proc.get_open_close_mask(full_oc_time_table, gates, slice_dict)
        # print("done sampledata")
        return SampleData(
            position=position.iloc[iloc_idx_arr],
            gates=gates,
            ts=ts,
            is_oc_time=is_oc_time,
            is_added_time=is_added_ts,
            controller=controller,
            oc_time_table=oc_time_table,
            trigger_slice=slice_dict,
            oc_mask=oc_mask,
            temperature=None,
            filltime=None,
            df_triangle=df_triangle,
            name=name
        )

    @classmethod
    def for_inference(
        cls, 
        sample_path: str, 
        time_step: ijt.Array[float, ijt.Shape["time_step"]],
        valve_value: float = 240.0,
        use_elem_idx: bool = True
    ):
        return cls._from_path_and_time_step(
            sample_path=sample_path, 
            time_step=time_step,
            valve_value=valve_value,
            use_elem_idx=use_elem_idx
        )

    @classmethod
    def for_train(
        cls, 
        sample_path: str, 
        num_of_time_step: int,
        node_subsample_size: tp.Optional[int] = 30_000,
        valve_value: float = 240.0,
        use_elem_idx: bool = True
    ):
        proc = _DataProcessor(sample_path, use_elem_idx=use_elem_idx)   
        temperature = proc.read_temperature_csv()
        time_step = temperature.columns.values.astype(float)
        time_step = np.random.choice(time_step, size=num_of_time_step, replace=False)

        base = cls._from_path_and_time_step(
            sample_path=sample_path,
            time_step=time_step,
            valve_value=valve_value,
            use_elem_idx=use_elem_idx
        )

        filltime = proc.read_filltime_csv(base.df_triangle)

        N = base.position.shape[0]
        if node_subsample_size is not None:
            sub_idx = np.random.choice(N, size=node_subsample_size, replace=False)
        else:
            sub_idx = np.arange(N)

        temperature = proc.adjust_target_with_pos(temperature, base.position)
        filltime = proc.adjust_target_with_pos(filltime, base.position)
        result = base._replace(position=base.position.iloc[sub_idx])
        temperature = temperature.loc[result.position.index, time_step].sort_index(axis=1)
        filltime = filltime.loc[result.position.index]
        result = result._replace(temperature=temperature)
        result = result._replace(filltime=filltime)

        return result
    
    def to_batch(
        self, 
        temperature_scale: float,
        vacuum_temperatue: float = 0.0
    ) -> BatchData:
        if self.temperature is not None:
            gt_temperature=self.temperature.fillna(vacuum_temperatue).values[np.newaxis, ...] * temperature_scale
        else:
            gt_temperature=None
        
        if self.filltime is not None:
            gt_filltime=self.filltime.fillna(-1).values[np.newaxis, ...]
        else:
            gt_filltime=None

        return BatchData(
            node_position=self.position.values[np.newaxis, ...],
            init_node_value=np.zeros(shape=(1, self.position.shape[0], 1)),
            valve_position=self.gates.loc[:,["X","Y","Z"]].values[np.newaxis, ...],
            valve_value=self.gates.loc[:,"valve_value"].values[np.newaxis, :, np.newaxis] * temperature_scale,
            valve_masker=self.oc_mask,
            ts=self.ts,
            temperature_scale=temperature_scale,
            gt_temperature=gt_temperature,
            gt_filltime=gt_filltime,
            is_added_time=self.is_added_time
        )

    @property
    def shape(self) -> str:
        info = f"""
        name: {self.name}
        position: {self.position.shape}
        gates: {self.gates.shape}
        ts: {self.ts.shape}
        controller : {self.controller.shape}
        oc_time_table : {self.oc_time_table.shape}
        temperature: {self.temperature.shape if self.temperature is not None else None}
        oc_mask: {self.oc_mask.op.shape if self.oc_mask is not None else None}
        is_oc_time: {self.is_oc_time.shape}
        triger_slice : {self.trigger_slice}
        """
        return info
    
    def __repr__(self) -> str:
        return self.shape