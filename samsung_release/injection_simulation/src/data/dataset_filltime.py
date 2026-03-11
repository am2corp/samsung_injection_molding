# %% ----------------------------------------
import typing as tp
import numpy as np
import pandas as pd
import pickle
from tqdm import tqdm
from einops import rearrange
from glob import glob

import tensorflow as tf
import tensorflow_datasets as tfds
tf.config.experimental.set_visible_devices([], 'GPU')

from injection_simulation.src import ij_types as ijt
# %% ----------------------------------------
def _get_shape(
    nt: tp.Sequence[tp.Optional[np.ndarray]]
) -> tp.List[tp.Optional[tp.Sequence[int]]]:
    return [x.shape for x in nt]
# %% ----------------------------------------
class NodeArrSet(tp.NamedTuple):
    position: ijt.Array[float,ijt.Shape["Node 3"]]
    filltime: ijt.Array[float,ijt.Shape["Node 1"]]
    temperature: ijt.Array[float,ijt.Shape["Node Time"]]
    pressure: ijt.Array[float,ijt.Shape["Node Time"]]
    node_idx: ijt.Array[float,ijt.Shape["Node 1"]]
    vp_pressure: ijt.Array[float,ijt.Shape["N 2"]]

    @property
    def shape(self):
        return NodeArrSet(*_get_shape(self))

class SysArrSet(tp.NamedTuple):
    properties: np.ndarray
    gate: np.ndarray
    density: np.ndarray
    time_step: np.ndarray

    @property
    def shape(self):
        return SysArrSet(*_get_shape(self))

class NodeArrSetForInference(tp.NamedTuple):
    position: np.ndarray
    node_idx: np.ndarray

    @property
    def shape(self):
        return NodeArrSet(*_get_shape(self))

class SysArrSetForInference(tp.NamedTuple):
    properties: np.ndarray
    gate: np.ndarray
    density: np.ndarray

    @property
    def shape(self):
        return SysArrSet(*_get_shape(self))
# %% ----------------------------------------
class Density(tp.NamedTuple):
    position: np.ndarray
    number: np.ndarray
    min_pos: np.ndarray
    max_pos: np.ndarray
    grid: np.ndarray
    filltime: tp.Optional[np.ndarray] = None
    temperature: tp.Optional[np.ndarray] = None
    pressure: tp.Optional[np.ndarray] = None

    @classmethod
    def from_nodes(
        cls, 
        nodes: NodeArrSet, 
        slice_num: int = 20, 
        with_target: bool = False, 
        with_empty_node: bool = False
    ) -> "Density":
        pos = nodes.position.reshape(-1,3)

        if with_target:
            time = nodes.filltime.reshape(-1,1)
            T = nodes.temperature.shape[-1]
            temp = nodes.temperature.reshape(-1,T)
            press = nodes.pressure.reshape(-1,T)

        min_pos = np.min(pos, axis=0)
        max_pos = np.max(pos, axis=0)

        slice_cp = complex(0,slice_num)
        xi,yi,zi = np.mgrid[min_pos[0]:max_pos[0]:slice_cp,
                            min_pos[1]:max_pos[1]:slice_cp,
                            min_pos[2]:max_pos[2]:slice_cp]
        grid = np.vstack([item.ravel() for item in [xi, yi, zi]]).T

        dr = (max_pos - min_pos)/slice_num

        pos_values = list()
        density_values = list()
        if with_target:
            time_values = list()
            temp_values = list()
            press_values = list()

        for idx in range(grid.shape[0]):
            min_bd = grid[idx] - dr/2
            max_bd = grid[idx] + dr/2
            cond = np.all(pos >= min_bd, axis=-1) & np.all(pos <= max_bd, axis=-1)
            _number = len(np.where(cond)[0])
            if with_empty_node or _number > 0:
                pos_values.append(grid[idx])
                density_values.append(_number)
            if (with_empty_node or _number > 0) and with_target:
            # if with_target:
                time_values.append(np.mean(time[cond], axis=0))
                temp_values.append(np.mean(temp[cond], axis=0))
                press_values.append(np.mean(press[cond], axis=0))
        pos_arr = np.stack(pos_values, axis=0)
        if with_target:
            time_arr = np.stack(time_values, axis=0)
            temp_arr = np.stack(temp_values, axis=0)
            press_arr = np.stack(press_values, axis=0)
        _number_arr = np.stack(density_values, axis=0)[...,np.newaxis]
        number_arr = _number_arr/pos.shape[0]
        
        return Density(
            position=pos_arr,
            number=number_arr,
            filltime=time_arr if with_target else None,
            temperature=temp_arr if with_target else None,
            pressure=press_arr if with_target else None,
            min_pos=min_pos,
            max_pos=max_pos,
            grid=grid,

        )

    @property
    def pos_with_number(self):
        return np.concatenate([self.position, self.number], axis=-1)
# %% ----------------------------------------
def get_gates_with_controller_setting(
    *,
    df_xyz:   pd.DataFrame,
    df_gate:  pd.DataFrame,
    df_vgc:  pd.DataFrame,
) -> np.ndarray:
    """
        gate 노드들을 (X,Y)좌표 기준으로 그룹핑 후
        ValveGateController feature를 붙여서 리턴

        RETURN
        gate:   np.ndarray (N,10) position
    """
    # Grouping gate nodes
    df_gate = df_gate.sort_values(['NodeId', 'ValveGateController'])
    df_gate = df_gate.drop_duplicates('NodeId')
    df_gate.loc[:,["X","Y","Z"]] = df_gate.loc[:,["X","Y","Z"]].round(4)
    df_gate = df_gate.sort_values(['X', 'Y', 'Z'])
    df_gate['NewGate'] = (abs(df_gate[['X', 'Y']]-df_gate[['X', 'Y']].shift(1))>0.001).any(axis=1)
    df_gate = df_gate.reset_index(drop=True)
    new_index = df_gate[df_gate['NewGate']].index
    df_gate['group'] = 0
    for k,ni in enumerate(new_index):
        df_gate.loc[ni:, 'group'] = k+1
    
    # if ValveGateController all nan, exception handling
    if ((df_gate['ValveGateController'].notna().sum()==0) and (len(df_vgc)==1)):
        df_gate['ValveGateController'] = 'default'
        df_vgc['Name'] = 'default'
    
    # Unify and assign ValveGateController values ​​within the same group
    group_vgc = df_gate.dropna().groupby('group')['ValveGateController'].unique().str[0]
    df_gate['ValveGateController'] = df_gate['group'].apply(lambda x: group_vgc[x])

    # merge and extract gate feature 
    vgc_columns = ['Name', 'InitialStateOfValveGate', 'Trigger',
                    'AtNodeNo','OpenAt', 'CloseAt']
    df_vgc = df_vgc[vgc_columns]
    df_vgc = df_vgc.copy()
    df_vgc['InitialStateOfValveGate'] = df_vgc['InitialStateOfValveGate'].map(lambda x: 1 if x=='Open' else 0)
    df_vgc['Trigger'] = df_vgc['Trigger'].map(lambda x: 1 if x=='Time' else 0)
    df_vgc['OpenAt'] = df_vgc['OpenAt'].str[:-2].astype(float)
    df_vgc['CloseAt'] = df_vgc['CloseAt'].str[:-2].astype(float)
    mask = (df_vgc['Trigger']==1)&(df_vgc['OpenAt']==0)
    df_vgc.loc[mask, 'InitialStateOfValveGate'] = 1
    df_vgc = pd.merge(df_vgc, df_xyz, left_on='AtNodeNo', right_index=True, how='left')
    df_vgc = df_vgc.drop(columns = ['IsBoundary', 'NodeType'])
    df_vgc = df_vgc.rename(columns={'X':'Trigger_X', 'Y':'Trigger_Y', 'Z':'Trigger_Z'})
    df_gate = pd.merge(df_gate, df_vgc.rename(columns={'Name': 'ValveGateController'}), on='ValveGateController', how='left')
    df_gate = df_gate.drop(columns=['Name', 'NodeId', 'ValveGateController', 'NewGate', 'group', 'AtNodeNo'])
    
    mask = df_gate['Trigger_X'].isnull()
    df_gate.loc[mask, 'Trigger_X'] = df_gate.loc[mask, 'X']
    df_gate.loc[mask, 'Trigger_Y'] = df_gate.loc[mask, 'Y']
    df_gate.loc[mask, 'Trigger_Z'] = df_gate.loc[mask, 'Z']
    gate = df_gate.values
    return gate.astype(float)
# %% ----------------------------------------
arrset_state = dict()
# %% ----------------------------------------
class ArraySet(tp.NamedTuple):
    """
    example:
    .. code-block:: python

    arrset = ArraySet.from_path_list(train_paths)
    ds = arrset.to_Dataset(
        node_size=2000,
        batch_size=16,
        shuffle=True,
        drop_remainder=True
    )

    ## one epoch
    for xy in tqdm(ds):
        loss, params, opt_state = train_step(
            params=params,
            opt_state=opt_state,
            pos=xy.nodes.position,
            cross_feature=xy.sys.properties,
            gt=xy.nodes.filltime
        ) 
    """
    nodes: tp.Union[NodeArrSet, tp.List[NodeArrSet], NodeArrSetForInference]
    sys: tp.Union[SysArrSet, tp.List[SysArrSet], SysArrSetForInference]

    @property
    def shape(self):
        return ArraySet(
            nodes=self.nodes.shape,
            sys=self.sys.shape
        )
    
    @property
    def for_train(self):
        return arrset_state[id(self)]

    @classmethod
    def to_num(cls, idx: str) -> int:
        return int(str(idx).replace("N",""))

    @classmethod
    def slice_time_step(
        cls,
        df: pd.DataFrame, 
        name: str, 
        time_step: np.ndarray
    ) -> tp.Tuple[tp.List[pd.DataFrame], tp.List[str]]:
        df_list = list()
        cols = list()
        for n, t in enumerate(time_step):
            _df = df.loc[df.Time==t].set_index("NodeIndex")["Value"]
            _df.name = f"{name}(t{n})"
            cols.append(_df.name)
            df_list.append(_df)
        return df_list, cols

    @classmethod
    def _from_dfs_impl_for_inference(
        cls, 
        df_xyz:pd.DataFrame,
        df_meta:pd.DataFrame,
        df_gate:pd.DataFrame,
        df_vgc:pd.DataFrame,
        df_runner:pd.DataFrame=None,
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        category: tp.Literal["stand","cover_rear"] = "stand"
    ) -> "ArraySet":
        
        df_gate['ValveGateController'] = df_gate['ValveGateController'].astype(object)
        df_vgc['Name'] = df_vgc['Name'].astype(object)

        n_id = "NodeIndex"
        xyz = ["X", "Y", "Z"]

        df_xyz = df_xyz.set_index(n_id)

        if not df_runner is None:
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(df_xyz.index, df_runner.index)
            df_xyz = df_xyz.loc[isnot_ruuner]

        gate = get_gates_with_controller_setting(
            df_xyz=df_xyz,
            df_gate=df_gate,
            df_vgc=df_vgc
        )
        if gate_with_padding is not None:
            gate_pad = np.zeros(shape=(gate_with_padding, gate.shape[-1]),dtype=float)
            gate_pad[:gate.shape[0],:] = gate
            gate = gate_pad

        node_arr_set = NodeArrSetForInference(
            position = df_xyz.loc[:,xyz].values, # (N,3)
            node_idx = df_xyz.index.values[:, np.newaxis] # (N,1)
        )
        
        density = Density.from_nodes(
            nodes = node_arr_set,
            slice_num = 20,
            with_empty_node = density_with_empty_node
        )

        df_meta = df_meta.drop(columns=[
            'ThermoplasticsMaterial', # string
            'VelocityPressureSwitchOverType', # string
            'D3', # 전부 0으로만 채워져 있어서 제외
            'A2' # 전부 51.6으로만 채워져 있어서 제외
        ])
        _pattern = r'(^\d+\.?\d*[eE]?[\+\-]?\d*)'
        for _col in df_meta:
            if df_meta[_col].dtype == float:
                continue
            else:
                df_meta[_col] = df_meta[_col].str.extract(_pattern).iloc[:,0].astype(float)
        if category.lower() == "stand":
            gate = gate[...,:3]

        return ArraySet(
            nodes = node_arr_set,
            sys = SysArrSetForInference(
                properties = df_meta.values[np.newaxis,...], # (1,1,9)
                gate = gate[np.newaxis, ...], # (1,5,3)
                density = density.pos_with_number[np.newaxis, ...], # (1,~300,4)
            )
        )

    @classmethod
    def _from_path_impl_for_inference(
        cls, 
        sample_path: str,
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        category: tp.Literal["stand","cover_rear"] = "stand"
    ) -> "ArraySet":
        df_xyz = pd.read_csv(f"{sample_path}/coordinates.csv")
        df_meta = pd.read_csv(f"{sample_path}/property.csv")
        df_gate = pd.read_csv(f"{sample_path}/gates.csv", dtype={'ValveGateController': object})
        df_vgc = pd.read_csv(f"{sample_path}/valve_gate_controllers.csv", dtype={'Name': object})

        n_id = "NodeIndex"
        xyz = ["X", "Y", "Z"]

        df_xyz = df_xyz.set_index(n_id)
        if glob(f"{sample_path}/runners.csv"):
            df_runner = pd.read_csv(f"{sample_path}/runners.csv")
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(df_xyz.index, df_runner.index)
            df_xyz = df_xyz.loc[isnot_ruuner]

        gate = get_gates_with_controller_setting(
            df_xyz=df_xyz,
            df_gate=df_gate,
            df_vgc=df_vgc
        )
        if gate_with_padding is not None:
            gate_pad = np.zeros(shape=(gate_with_padding, gate.shape[-1]),dtype=float)
            gate_pad[:gate.shape[0],:] = gate
            gate = gate_pad

        node_arr_set = NodeArrSetForInference(
            position = df_xyz.loc[:,xyz].values, # (N,3)
            node_idx = df_xyz.index.values[:, np.newaxis] # (N,1)
        )
        
        density = Density.from_nodes(
            nodes = node_arr_set,
            slice_num = 20,
            with_empty_node = density_with_empty_node
        )

        df_meta = df_meta.drop(columns=[
            'ThermoplasticsMaterial', # string
            'VelocityPressureSwitchOverType', # string
            'D3', # 전부 0으로만 채워져 있어서 제외
            'A2' # 전부 51.6으로만 채워져 있어서 제외
        ])
        _pattern = r'(^\d+\.?\d*[eE]?[\+\-]?\d*)'
        for _col in df_meta:
            if df_meta[_col].dtype == float:
                continue
            else:
                df_meta[_col] = df_meta[_col].str.extract(_pattern).iloc[:,0].astype(float)
        if category.lower() == "stand":
            gate = gate[...,:3]

        return ArraySet(
            nodes = node_arr_set,
            sys = SysArrSetForInference(
                properties = df_meta.values[np.newaxis,...], # (1,1,9)
                gate = gate[np.newaxis, ...], # (1,5,3)
                density = density.pos_with_number[np.newaxis, ...], # (1,~300,4)
            )
        )

    @classmethod
    def _from_dfs_impl_for_train(
        cls,
        df_xyz:pd.DataFrame,
        df_meta:pd.DataFrame,
        df_gate:pd.DataFrame,
        df_vgc:pd.DataFrame,
        df_time:pd.DataFrame=None,
        df_tempff:pd.DataFrame=None, # Flow Front Temperature
        df_runner:pd.DataFrame=None,
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        category: tp.Literal["stand", "cover_rear"] = "stand"
    )-> "ArraySet":

        df_gate['ValveGateController'] = df_gate['ValveGateController'].astype(object)
        df_vgc['Name'] = df_vgc['Name'].astype(object)

        n_id = "NodeIndex"
        xyz = ["X", "Y", "Z"]

        df_xyz = df_xyz.set_index(n_id)

        if not df_runner is None:
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(df_xyz.index, df_runner.index)
            df_xyz = df_xyz.loc[isnot_ruuner]

        if not df_time is None:
            df_time[n_id] = df_time[n_id].apply(cls.to_num)
            df_time = df_time.set_index(n_id)["Value"]
            df_time.name = "filltime"
        
        indices = df_xyz.index
        if df_time is not None:
            indices = np.intersect1d(df_xyz.index, df_time.index)

        gate = get_gates_with_controller_setting(
            df_xyz=df_xyz.loc[indices],
            df_gate=df_gate,
            df_vgc=df_vgc
        )
        if gate_with_padding is not None:
            gate_pad = np.zeros(shape=(gate_with_padding, gate.shape[-1]),dtype=float)
            gate_pad[:gate.shape[0],:] = gate
            gate = gate_pad

        isnot_gate = (df_xyz["NodeType"].str.lower() != "gate")
        df_xyz = df_xyz.loc[isnot_gate]

        indices = df_xyz.index
        if df_time is not None:
            indices = np.intersect1d(df_xyz.index, df_time.index)

        if df_tempff is not None:
            df_tempff[n_id] = df_tempff[n_id].apply(cls.to_num)
            df_tempff = df_tempff.set_index(n_id)["Value"]
            df_tempff.name = "temperature_flowfront"
        else:
            df_tempff = None

        df_tot = pd.concat([df_xyz.loc[:,xyz], df_time, df_tempff], axis=1)
        df_tot = df_tot.loc[indices]
        df_tot.iloc[:,3:] = df_tot.iloc[:,3:].fillna(0)

        temperature = None
        if df_tempff is not None:
            df_tot["temperature_flowfront"] = (df_tot["temperature_flowfront"]-360)/200
            temperature = df_tot['temperature_flowfront'].values[:,np.newaxis]

        filltime = None
        if df_time is not None:
            filltime = df_tot["filltime"].values[...,np.newaxis]

        node_arr_set = NodeArrSet(
            position = df_tot.loc[:,xyz].values, # (N,3)
            filltime = filltime, # (N,1)
            temperature = temperature,
            pressure = None,
            vp_pressure = None,
            node_idx = df_tot.index.values[:, np.newaxis] # (N,1)
        )
        
        density = Density.from_nodes(
            nodes = node_arr_set,
            slice_num = 20,
            with_empty_node = density_with_empty_node
        )

        df_meta = df_meta.drop(columns=[
            'ThermoplasticsMaterial', # string
            'VelocityPressureSwitchOverType', # string
            'D3', # 전부 0으로만 채워져 있어서 제외
            'A2' # 전부 51.6으로만 채워져 있어서 제외
        ])
        # 컬럼에서 2.0이아닌 2로 표기된 경우가 있어서 에러처리
        _pattern = r'(^\d+\.?\d*[eE]?[\+\-]?\d+)'
        for _col in df_meta:
            if df_meta[_col].dtype == float:
                continue
            else:
                df_meta[_col] = df_meta[_col].str.extract(_pattern).iloc[:,0].astype(float)

        if category.lower() == "stand":
            gate = gate[...,:3]

        # TODO: Add clampforce in the data

        return ArraySet(
            nodes = node_arr_set,
            sys = SysArrSet(
                properties = df_meta.values[np.newaxis,...], # (1,1,9)
                time_step = None,
                gate = gate[np.newaxis, ...], # (1,...,3) or (1,...,10)
                density = density.pos_with_number[np.newaxis, ...], # (1,~300,4)
            )
        )

    @classmethod
    def _from_path_impl_for_train(
        cls, 
        sample_path: str,
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        category: tp.Literal["stand", "cover_rear"] = "stand"
    ) -> "ArraySet":
        df_xyz = pd.read_csv(f"{sample_path}/coordinates.csv")
        df_meta = pd.read_csv(f"{sample_path}/property.csv")
        df_gate = pd.read_csv(f"{sample_path}/gates.csv", dtype={'ValveGateController': object})
        df_vgc = pd.read_csv(f"{sample_path}/valve_gate_controllers.csv", dtype={'Name': object})

        n_id = "NodeIndex"
        xyz = ["X", "Y", "Z"]

        df_xyz = df_xyz.set_index(n_id)

        if glob(f"{sample_path}/runners.csv"):
            df_runner = pd.read_csv(f"{sample_path}/runners.csv")
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(df_xyz.index, df_runner.index)
            df_xyz = df_xyz.loc[isnot_ruuner]

        df_time = pd.read_csv(f"{sample_path}/filltime.csv")
        try:
            df_tempff = pd.read_csv(f"{sample_path}/temperature_flowfront.csv")
        except:
            df_tempff = None

        # df_press = pd.read_csv(f"{sample_path}/pressure.csv")

        try: 
            df_vppress = pd.read_csv(f"{sample_path}/pressure_vp_sw.csv")
            df_vppress = df_vppress.rename(columns={'Value':'VPPressure'})
        except:
            df_vppress = None

        df_time[n_id] = df_time[n_id].apply(cls.to_num)
        if df_tempff is not None:
            df_tempff[n_id] = df_tempff[n_id].apply(cls.to_num)
            df_tempff = df_tempff.set_index(n_id)["Value"]
            df_tempff.name='flowfront'

            df_tempff = (df_tempff-360)/200
        # df_press[n_id] = df_press[n_id].apply(cls.to_num)
        df_time = df_time.set_index(n_id)["Value"]
        df_time.name = "filltime"
        if df_vppress is not None:
            df_vppress[n_id] = df_vppress[n_id].apply(cls.to_num)
            df_vppress.set_index(n_id,inplace=True)

        indices = np.intersect1d(df_xyz.index, df_time.index)

        gate = get_gates_with_controller_setting(
            df_xyz=df_xyz.loc[indices],
            df_gate=df_gate,
            df_vgc=df_vgc
        )
        if gate_with_padding is not None:
            gate_pad = np.zeros(shape=(gate_with_padding, gate.shape[-1]),dtype=float)
            gate_pad[:gate.shape[0],:] = gate
            gate = gate_pad

        isnot_gate = (df_xyz["NodeType"].str.lower() != "gate")
        df_xyz = df_xyz.loc[isnot_gate]

        indices = np.intersect1d(df_xyz.index, df_time.index)

        # if df_temp is not None:
        #     time_step = df_temp.Time.unique()
        #     df_temp_ls, cols_temp = cls.slice_time_step(df_temp, name="T", time_step=time_step)

        #     df_temp_ls_unique = list()
        #     for df_tmp in df_temp_ls:
        #         df_temp_ls_unique.append(df_tmp.reset_index().drop_duplicates(subset='NodeIndex', keep='first').set_index('NodeIndex'))
        #     df_temp_ls = df_temp_ls_unique

        # else:
        #     time_step = df_press.Time.unique()
        #     df_temp_ls = [None]
        #     cols_temp = list()

        # df_press_ls, cols_press = cls.slice_time_step(df_press, name="P", time_step=time_step)

        if df_vppress is not None:
            indices = np.intersect1d(indices,df_vppress.index)

        df_tot = pd.concat([df_xyz.loc[:,xyz], df_time, df_tempff], axis=1)
        df_tot = df_tot.loc[indices]
        df_tot.iloc[:,3:] = df_tot.iloc[:,3:].fillna(0)
        
        node_arr_set = NodeArrSet(
            position = df_tot.loc[:,xyz].values, # (N,3)
            filltime = df_tot["filltime"].values[...,np.newaxis], # (N,1)
            temperature = df_tot['flowfront'].values[...,np.newaxis], # (N, T)
            pressure = None, # df_tot.loc[:,cols_press].values, # (N, T),
            vp_pressure = None, #df_tot["VPPressure"].values[...,np.newaxis] if "VPPressure" in df_tot.columns else df_tot[list()].values, # (N, 1)
            node_idx = df_tot.index.values[:, np.newaxis] # (N,1)
        )
        
        density = Density.from_nodes(
            nodes = node_arr_set,
            slice_num = 20,
            with_empty_node = density_with_empty_node
        )

        df_meta = df_meta.drop(columns=[
            'ThermoplasticsMaterial', # string
            'VelocityPressureSwitchOverType', # string
            'D3', # 전부 0으로만 채워져 있어서 제외
            'A2' # 전부 51.6으로만 채워져 있어서 제외
        ])
        # 컬럼에서 2.0이아닌 2로 표기된 경우가 있어서 에러처리
        _pattern = r'(^\d+\.?\d*[eE]?[\+\-]?\d+)'
        for _col in df_meta:
            if df_meta[_col].dtype == float:
                continue
            else:
                df_meta[_col] = df_meta[_col].str.extract(_pattern).iloc[:,0].astype(float)

        if category.lower() == "stand":
            gate = gate[...,:3]

        # TODO: Add clampforce in the data

        return ArraySet(
            nodes = node_arr_set,
            sys = SysArrSet(
                properties = df_meta.values[np.newaxis,...], # (1,1,9)
                time_step = None, # time_step[np.newaxis, np.newaxis,...], # (1,1,T)
                gate = gate[np.newaxis, ...], # (1,...,3) or (1,...,10)
                density = density.pos_with_number[np.newaxis, ...], # (1,~300,4)
            )
        )

    @classmethod
    def from_path(
        cls, 
        sample_path: str,
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        for_train: bool = False,
        category: tp.Literal["stand", "cover_rear"] = "stand"
    ) -> "ArraySet":
        if for_train:
            arrset = cls._from_path_impl_for_train(
                sample_path, 
                density_with_empty_node = density_with_empty_node,
                gate_with_padding = gate_with_padding,
                category=category
            )
        else:
            arrset = cls._from_path_impl_for_inference(
                sample_path, 
                density_with_empty_node = density_with_empty_node,
                gate_with_padding = gate_with_padding,
                category=category
            )
        arrset_state[id(arrset)] = for_train
        return arrset
    
    def _reshape_and_add_sys(self, batch_size: int, for_train: bool = False):
        if for_train:
            _NodeCls = NodeArrSet
            _SysCls = SysArrSet
        else:
            _NodeCls = NodeArrSetForInference
            _SysCls = SysArrSetForInference
        
        def _fn(nodes):
            new_nodes = _NodeCls(*[
                rearrange(n,"(b n) c -> b n c",b=batch_size) 
                for n in nodes
            ])
            new_sys = _SysCls(*[
                np.repeat(a,repeats=batch_size,axis=0)
                for a in self.sys
            ])
            return ArraySet(nodes=new_nodes, sys=new_sys)
        return _fn

    def _to_Dataset_impl(
        self,
        node_size: int,
        batch_size: int = 1, 
        preprocess: tp.Optional[tp.Callable] = None,
        shuffle: bool = False,
        drop_remainder:bool = False,
        postprocess: tp.Optional[tp.Callable] = None,
        for_train: bool = False
    ) -> tf.data.Dataset:
        ds = tf.data.Dataset.from_tensor_slices(self.nodes)

        if shuffle:
            ds = ds.shuffle(len(ds), reshuffle_each_iteration=True)
        
        if preprocess is not None:
            ds = ds.map(preprocess)

        ds = ds.batch(
            batch_size*node_size, 
            drop_remainder=drop_remainder
        )

        _map_fn = self._reshape_and_add_sys(batch_size, for_train=for_train)
        ds = ds.map(_map_fn)
        if postprocess is not None:
            ds = ds.map(postprocess)
        return ds
    
    @classmethod
    def from_path_list(
        cls, 
        path_list: tp.Sequence[str],
        density_with_empty_node: bool = False,
        gate_with_padding: tp.Optional[int] = None,
        for_train: bool = False,
        category: tp.Literal["stand", "cover_rear"] = "stand"
    ) -> "ArraySet":
        nodes_list = list()
        sys_list = list()
        
        for path in tqdm(path_list):
            try:
                _arrset = cls.from_path(
                    path,
                    density_with_empty_node = density_with_empty_node,
                    gate_with_padding = gate_with_padding,
                    for_train=for_train,
                    category=category
                )
            except:
                raise ValueError(f"error occured in [ path : {path} ]")
            nodes_list.append(_arrset.nodes)
            sys_list.append(_arrset.sys)
        
        arrset = ArraySet(
            nodes=nodes_list,
            sys=sys_list,
        )
        arrset_state[id(arrset)] = for_train
        return arrset
    
    def to_Dataset(
        self,
        node_size: int,
        batch_size: int = 1, 
        preprocess: tp.Optional[tp.Callable] = None,
        shuffle: bool = False,
        drop_remainder:bool = False,
        postprocess: tp.Optional[tp.Callable] = None
    ) -> tp.Iterator[tp.Union["ArraySet",ijt.Array_or_Pytree]]:
        if (batch_size > 1):
            assert drop_remainder, "please set drop_remainer=True when (batch_size > 1)."

        for_train = arrset_state[id(self)]

        if not (
            isinstance(self.sys, SysArrSet) 
            or 
            isinstance(self.sys, SysArrSetForInference)
        ):
            ds_list = [
                ArraySet(nodes=n,sys=s)._to_Dataset_impl(
                    node_size=node_size,
                    batch_size=batch_size,
                    preprocess=preprocess,
                    shuffle=shuffle,
                    drop_remainder=drop_remainder,
                    postprocess=postprocess,
                    for_train=for_train
                ) for n, s in zip(self.nodes, self.sys)
            ]
            
            idx_list = list()
            for i, _ds in enumerate(ds_list):
                idx_list += [i]*len(_ds)
            print(f">> {len(idx_list)=}")
            idx_ds = tf.data.Dataset.from_tensor_slices(np.array(idx_list,dtype=np.int64))
            
            if shuffle:
                idx_ds = idx_ds.shuffle(len(idx_ds),reshuffle_each_iteration=True)
                
            ds = tf.data.Dataset.choose_from_datasets(
                datasets=ds_list,
                choice_dataset=idx_ds,
                stop_on_empty_dataset=True
            )
            ds = ds.prefetch(buffer_size=batch_size)
            ds = tfds.as_numpy(ds)
            ds._len_hint = len(idx_list)
            return ds
        else:
            ds = self._to_Dataset_impl(
                node_size=node_size,
                batch_size=batch_size,
                preprocess=preprocess,
                shuffle=shuffle,
                drop_remainder=drop_remainder,
                postprocess=postprocess,
                for_train=for_train
            )
            ds = ds.prefetch(buffer_size=batch_size)
            return tfds.as_numpy(ds)
# %% ----------------------------------------
class FilltimeBatchData(tp.NamedTuple):
    node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]]
    properties: ijt.Array[float, ijt.Shape["batch ... dim_properties"]]
    gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]]
    density: ijt.Array[float, ijt.Shape["batch density_idx xyzn"]]
    filltime: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    vp_pressure: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    node_idx: tp.Optional[ijt.Array[int, ijt.Shape["node_idx 1"]]] = None
    init_dist: tp.Optional[ijt.Array[float,ijt.Shape["batch node_idx 1"]]] = None

class FlowfrontBatchData(tp.NamedTuple): 
    node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]]
    properties: ijt.Array[float, ijt.Shape["batch ... dim_properties"]]
    gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]]
    density: ijt.Array[float, ijt.Shape["batch density_idx xyzn"]]
    temperature: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    vp_pressure: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    node_idx: tp.Optional[ijt.Array[int, ijt.Shape["node_idx 1"]]] = None
    init_dist: tp.Optional[ijt.Array[float,ijt.Shape["batch node_idx 1"]]] = None
# %% ----------------------------------------
def _transform_data(arrset: ArraySet):
    return FilltimeBatchData(
        node_position=arrset.nodes.position,
        properties= arrset.sys.properties,
        gates=arrset.sys.gate,
        density=arrset.sys.density,
        filltime=arrset.nodes.filltime,
        vp_pressure=arrset.nodes.vp_pressure
    )
# %% ----------------------------------------
class FilltimeSampleData(tp.NamedTuple):
    arrset: ArraySet
    for_train_check: bool
    category: str

    @classmethod
    def load_position(cls, sample_path: str) -> ijt.DataFrame[ijt.Shape["row: node_idx | col: xyz"]]:
        df_xyz = pd.read_csv(f"{sample_path}/coordinates.csv")

        n_id = "NodeIndex"
        xyz = ["X", "Y", "Z"]

        df_xyz = df_xyz.set_index(n_id)

        if glob(f"{sample_path}/runners.csv"):
            df_runner = pd.read_csv(f"{sample_path}/runners.csv")
            df_runner = df_runner.set_index("NodeId")
            isnot_ruuner = np.setdiff1d(df_xyz.index, df_runner.index)
            df_xyz = df_xyz.loc[isnot_ruuner]
        
        position = df_xyz.loc[:,xyz] # (N,3)
        return position

    @classmethod
    def for_inference(cls, sample_path: str, category: tp.Literal["stand", "cover_rear"]):
        arrset = ArraySet.from_path(
            sample_path=sample_path,
            density_with_empty_node=True,
            for_train=False,
            category=category
        )
        return cls(arrset, for_train_check=False, category=category)
    
    @classmethod
    def for_inference_from_dfs(cls, 
                            df_xyz:pd.DataFrame,
                            df_meta:pd.DataFrame,
                            df_gate:pd.DataFrame,
                            df_vgc:pd.DataFrame,
                            df_runner:pd.DataFrame,
                            category: tp.Literal["stand", "cover_rear"]):
        arrset = ArraySet._from_dfs_impl_for_inference(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            density_with_empty_node=True,
            category=category
        )
        return cls(arrset, for_train_check=False, category=category)

    @classmethod
    def for_train(cls, sample_path: str, category: tp.Literal["stand", "cover_rear"]):
        arrset = ArraySet.from_path(
            sample_path=sample_path,
            density_with_empty_node=True,
            for_train=True,
            category=category
        )
        return cls(arrset, for_train_check=True, category=category)
    
    @classmethod
    def for_train_from_dfs(cls, 
                            df_xyz:pd.DataFrame,
                            df_meta:pd.DataFrame,
                            df_gate:pd.DataFrame,
                            df_vgc:pd.DataFrame,
                            df_runner:pd.DataFrame,
                            df_tempff:pd.DataFrame,
                            category: tp.Literal["stand", "cover_rear"]):
        arrset = ArraySet._from_dfs_impl_for_train(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            df_tempff=df_tempff,
            df_time=None,
            density_with_empty_node=True,
            category=category
        )
        return cls(arrset, for_train_check=True, category=category)

    def to_batch(
        self,
        use_tfds: bool = False,
        batched_node_size: tp.Optional[int] = 10_000,
        with_features: bool = True,
        **kwargs
    ) -> FilltimeBatchData:
        if not self.for_train_check:
            node_position = self.arrset.nodes.position
            if node_position.ndim < self.arrset.sys.density.ndim:
                node_position = node_position[np.newaxis, ...]
            init_dist = None
            if with_features:
                init_dist = self._compute_dist_features(
                    gates = self.arrset.sys.gate,
                    node_position = node_position
                )
            return FilltimeBatchData(
                node_position=node_position,
                properties=self.arrset.sys.properties,
                gates=self.arrset.sys.gate,
                density=self.arrset.sys.density,
                filltime=None,
                vp_pressure=None,
                node_idx=self.arrset.nodes.node_idx,
                init_dist=init_dist
            )
        else:
            if use_tfds:
                return self.arrset.to_Dataset(
                    node_size=batched_node_size,
                    postprocess=_transform_data
                )
            else:
                node_position = self.arrset.nodes.position
                filltime = self.arrset.nodes.filltime
                vp_pressure = self.arrset.nodes.vp_pressure
                if node_position.ndim < self.arrset.sys.density.ndim:
                    node_position = node_position[np.newaxis, ...]
                if filltime is not None:
                    if filltime.ndim < self.arrset.sys.density.ndim:
                        filltime = filltime[np.newaxis, ...]
                if vp_pressure is not None:
                    if vp_pressure.ndim < self.arrset.sys.density.ndim:
                        vp_pressure = vp_pressure[np.newaxis, ...]

                N = filltime.squeeze().shape[0]
                if batched_node_size is not None:
                    sub_idx = np.random.choice(N, size=batched_node_size, replace=False)
                else:
                    sub_idx = np.arange(N)

                init_dist = None
                if with_features:
                    init_dist = self._compute_dist_features(
                        gates = self.arrset.sys.gate,
                        node_position = node_position[:,sub_idx,:]
                    )

                return FilltimeBatchData(
                    node_position=node_position[:,sub_idx,:],
                    properties=self.arrset.sys.properties,
                    gates=self.arrset.sys.gate,
                    density=self.arrset.sys.density,
                    filltime=filltime[:,sub_idx,:],
                    # vp_pressure=vp_pressure[:,sub_idx,:],
                    vp_pressure=None,
                    node_idx=self.arrset.nodes.node_idx[sub_idx],
                    init_dist=init_dist
                )
            
    def _compute_dist_features(
        self,
        gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]],
        node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]],
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        
        gates = gates
        init_mask = np.where(gates[...,3]==1)
        gates_init = gates[init_mask][None]
        gates_init_pos = gates_init[...,:3]

        node_pos = node_position
        dist = np.linalg.norm(np.expand_dims(node_pos,axis=2) - np.expand_dims(gates_init_pos,axis=1),axis=-1)
        init_dist = np.min(dist,axis=-1,keepdims=True)

        return init_dist

# %% ----------------------------------------
class FlowfrontSampleData(FilltimeSampleData):
    def to_batch(
        self,
        use_tfds: bool = False,
        batched_node_size: tp.Optional[int] = 10_000,
        with_features: bool = True,
        **kwargs
    ) -> FlowfrontBatchData:
        if not self.for_train_check:
            node_position = self.arrset.nodes.position
            if node_position.ndim < self.arrset.sys.density.ndim:
                node_position = node_position[np.newaxis, ...]
            init_dist = None
            if with_features:
                init_dist = self._compute_dist_features(
                    gates = self.arrset.sys.gate,
                    node_position = node_position
                )
            return FlowfrontBatchData(
                node_position=node_position,
                properties=self.arrset.sys.properties,
                gates=self.arrset.sys.gate,
                density=self.arrset.sys.density,
                temperature=None,
                vp_pressure=None,
                node_idx=self.arrset.nodes.node_idx,
                init_dist=init_dist
            )
        else:
            if use_tfds:
                return self.arrset.to_Dataset(
                    node_size=batched_node_size,
                    postprocess=_transform_data
                )
            else:
                node_position = self.arrset.nodes.position
                temperature = self.arrset.nodes.temperature
                if node_position.ndim < self.arrset.sys.density.ndim:
                    node_position = node_position[np.newaxis, ...]
                if temperature is not None:
                    if temperature.ndim < self.arrset.sys.density.ndim:
                        temperature = temperature[np.newaxis, ...]

                N = temperature.squeeze().shape[0]
                if batched_node_size is not None:
                    sub_idx = np.random.choice(N, size=batched_node_size, replace=False)
                else:
                    sub_idx = np.arange(N)

                init_dist = None
                if with_features:
                    init_dist = self._compute_dist_features(
                        gates = self.arrset.sys.gate,
                        node_position = node_position[:,sub_idx,:]
                    )

                return FlowfrontBatchData(
                    node_position=node_position[:,sub_idx,:],
                    properties=self.arrset.sys.properties,
                    gates=self.arrset.sys.gate,
                    density=self.arrset.sys.density,
                    temperature=temperature[:,sub_idx,:],
                    vp_pressure=None,
                    node_idx=self.arrset.nodes.node_idx[sub_idx],
                    init_dist=init_dist
                )
# %% ----------------------------------------
