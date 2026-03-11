# %% ----------------------------------------
import typing as tp
import jax
import pandas as pd
# %% ----------------------------------------
Ts = tp.TypeVarTuple("Ts")
Shape = tp.Literal

class Array(jax.Array, tp.Generic[*Ts]): pass
class DataFrame(pd.DataFrame, tp.Generic[*Ts]): pass
class Series(pd.Series, tp.Generic[*Ts]): pass
# %% ----------------------------------------
# Array = jax.Array
Loss = jax.Array
Metric = jax.Array

ParamsDict = tp.Mapping[str, tp.Union[jax.Array, "ParamsDict"]]
Pytree = tp.Union[
    tp.Dict[str, jax.Array],
    tp.Sequence[jax.Array],
    tp.Dict[str,"Pytree"],
    tp.Sequence["Pytree"]
]
Array_or_Pytree = tp.Union[jax.Array, Pytree]
Dataset = tp.Iterable[Array_or_Pytree]

Initializer = jax.nn.initializers.Initializer
# %% ----------------------------------------
class TotModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        node_position: Array[float, Shape["1 elem_idx 3"]],
        node_value: Array[float, Shape["1 elem_idx 2"]],
        valve_position: Array[float, Shape["1 gate_idx 3"]],
        valve_value: Array[float, Shape["1 gate_idx 1"]],
        valve_mask: Array[float, Shape["1 gate_idx 1"]],
        delta_t: float
    ) -> Array[float, Shape["1 elem_idx 2"]]: pass
# %% ----------------------------------------
class TemperatureModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        node_position: Array[float, Shape["1 elem_idx 3"]],
        node_value: Array[float, Shape["1 elem_idx 1"]],
        valve_position: Array[float, Shape["1 gate_idx 3"]],
        valve_value: Array[float, Shape["1 gate_idx 1"]],
        valve_mask: Array[float, Shape["1 gate_idx 1"]],
        delta_t: float
    ) -> Array[float, Shape["1 elem_idx 1"]]: pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        node_position: Array[float, Shape["1 elem_idx 3"]],
        node_value: Array[float, Shape["1 elem_idx 1"]],
        valve_position: Array[float, Shape["1 gate_idx 3"]],
        valve_value: Array[float, Shape["1 gate_idx 1"]],
        valve_mask: Array[float, Shape["1 gate_idx 1"]],
        delta_t: float
    ) -> ParamsDict: pass
# %% ----------------------------------------
class FillTimeModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        node_position: Array[float, Shape["batch node_idx xyz"]],
        properties: Array[float, Shape["batch ... dim_properties"]],
        gates: Array[float, Shape["batch gate_idx xyz+vgc"]],
        density: Array[float, Shape["batch density_idx xyz+n"]]
    ) -> Array[float, Shape["batch node_idx 1"]]: pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        node_position: Array[float, Shape["batch node_idx xyz"]],
        properties: Array[float, Shape["batch ... dim_properties"]],
        gates: Array[float, Shape["batch gate_idx xyz+vgc"]],
        density: Array[float, Shape["batch density_idx xyz+n"]]
    ) -> ParamsDict: pass
# %% ----------------------------------------
class PhoneFillTimeModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        runner_dist: Array[float, Shape["n_run, 1"]],
        runner_features: Array[float, Shape["n_runner, input_dim"]],
        runner_edge_features: Array[float, Shape["n_run_edge, input_dim"]],
        runner_senders: Array[int, Shape["n_run_edge"]],
        runner_receivers: Array[int, Shape["n_run_edge"]],
        # runner_sorted_idx: Array[int,Shape['n_run']],
        # runner_parent_map: tp.Dict[int,int],
        # runner_edge_feature_index_map: tp.Dict[tp.Tuple[int,int],int],
        
        linker_run_prod_idx: Array[int, Shape["n_linker, 2"]],

        properties: Array[float, Shape["1, n_prop"]],

        product_linker_features: Array[float, Shape["n_prod, feat_dim"]],
        product_coordinates: Array[float,Shape['n_prod, xyz']],
        product_distance: Array[float,Shape['n_prod, 1']],
        product_senders: Array[int,Shape['n_prod_edge']],
        product_receivers: Array[int,Shape['n_prod_edge']],
        n2g_receivers: Array[int,Shape['n_grid_edge']],
        n2g_senders: Array[int,Shape['n_grid_edge']],

        grid_density: Array[float,Shape['n_grid, 1']],
        grid_coordinates:Array[float,Shape['n_grd, xyz']],
    ) -> tp.Tuple[Array[float,Shape['n_runner,1']],Array[float,Shape['n_product,1']]]: 
        pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        runner_dist: Array[float, Shape["n_run, 1"]],
        runner_features: Array[float, Shape["n_runner, input_dim"]],
        runner_edge_features: Array[float, Shape["n_run_edge, input_dim"]],
        runner_senders: Array[int, Shape["n_run_edge"]],
        runner_receivers: Array[int, Shape["n_run_edge"]],
        # runner_sorted_idx: Array[int,Shape['n_run']],
        # runner_parent_map: tp.Dict[int,int],
        # runner_edge_feature_index_map: tp.Dict[tp.Tuple[int,int],int],
        
        linker_run_prod_idx: Array[int, Shape["n_linker, 2"]],

        properties: Array[float, Shape["1, n_prop"]],

        product_linker_features: Array[float, Shape["n_prod, feat_dim"]],
        product_coordinates: Array[float,Shape['n_prod, xyz']],
        product_distance: Array[float,Shape['n_prod, 1']],
        product_senders: Array[int,Shape['n_prod_edge']],
        product_receivers: Array[int,Shape['n_prod_edge']],
        n2g_receivers: Array[int,Shape['n_grid_edge']],
        n2g_senders: Array[int,Shape['n_grid_edge']],

        grid_density: Array[float,Shape['n_grid, 1']],
        grid_coordinates:Array[float,Shape['n_grd, xyz']],
    ) -> ParamsDict: pass
# %% ----------------------------------------
class ClampforceModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        node_thickness: Array[float, Shape["n_nodes, 1"]],
        node_gate_id: Array[int, Shape["n_node"]],
        gate_coord: Array[float, Shape["n_gate, xy"]],
        gate_init_state: Array[int, Shape["n_gate, 1"]],
        gate_area: Array[float, Shape["n_gate, 1"]],
        gate_last2bound: Array[float, Shape["n_gates, 3"]],
        gate_times: Array[float, Shape["ts, n_gates, 2"]],
        gate_init_id: Array[int, Shape["n_gate"]],
        properties: Array[float, Shape["1, n_prop"]],
    ) -> tp.Tuple[Array[float, Shape["n_node, 1"]], Array[float, Shape["n_gates, 1"]]]:
        pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        node_thickness: Array[float, Shape["n_nodes, 1"]],
        node_gate_id: Array[int, Shape["n_node"]],
        gate_coord: Array[float, Shape["n_gate, xy"]],
        gate_init_state: Array[int, Shape["n_gate, 1"]],
        gate_area: Array[float, Shape["n_gate, 1"]],
        gate_last2bound: Array[float, Shape["n_gates, 3"]],
        gate_times: Array[float, Shape["ts, n_gates, 2"]],
        gate_init_id: Array[int, Shape["n_gate"]],
        properties: Array[float, Shape["1, n_prop"]],
    ) -> ParamsDict: pass
# %% ----------------------------------------
class PhoneDeflectionModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        coordinates: Array[float, Shape["n_nodes, xyz"]],
        distance: Array[float, Shape["n_nodes"]],
        senders: Array[int, Shape["n_edges"]],
        receivers: Array[int, Shape["n_edges"]],
        n2g_receivers: Array[int, Shape["n2g_edges"]],
        n2g_senders: Array[int,Shape['n2g_edges']],
        grid_density: Array[float,Shape['n_grid']],
        grid_coordinates:Array[float,Shape['n_grid, xyz']],
        properties: Array[float,Shape['1, n_prop']]
    ) -> Array[float, Shape["n_nodes, xyz"]]:
        pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        coordinates: Array[float, Shape["n_nodes, xyz"]],
        distance: Array[float, Shape["n_nodes"]],
        senders: Array[int, Shape["n_edges"]],
        receivers: Array[int, Shape["n_edges"]],
        n2g_receivers: Array[int, Shape["n2g_edges"]],
        n2g_senders: Array[int,Shape['n2g_edges']],
        grid_density: Array[float,Shape['n_grid']],
        grid_coordinates:Array[float,Shape['n_grid, xyz']],
        properties: Array[float,Shape['1, n_prop']]
    ) -> ParamsDict: pass
# %% ----------------------------------------
class FlowfrontModel(tp.Protocol):
    params: ParamsDict

    def apply(
        self, 
        params: ParamsDict, 
        node_position: Array[float, Shape["batch node_idx xyz"]],
        properties: Array[float, Shape["batch ... dim_properties"]],
        gates: Array[float, Shape["batch gate_idx xyz+vgc"]],
        density: Array[float, Shape["batch density_idx xyz+n"]]
    ) -> Array[float, Shape["batch node_idx 1"]]: pass

    def init(
        self, 
        rngs: Array[int, Shape["2"]], 
        node_position: Array[float, Shape["batch node_idx xyz"]],
        properties: Array[float, Shape["batch ... dim_properties"]],
        gates: Array[float, Shape["batch gate_idx xyz+vgc"]],
        density: Array[float, Shape["batch density_idx xyz+n"]]
    ) -> ParamsDict: pass
# %% ----------------------------------------
_T = tp.TypeVar("_T")

class Category(tp.NamedTuple, tp.Generic[_T]):
    STAND: _T
    COVER_REAR: _T
    PHONE: _T

    def __getitem__(self, key: tp.Union[str, int]) -> _T:
        if isinstance(key, str):
            _key = key.upper()
        elif isinstance(key, int):
            _key = self._fields[key]
        else:
            raise KeyError(f"{key} is not found.")
        return getattr(self, _key)
# %% ----------------------------------------
class Loss_fn(tp.Protocol):
    def __call__(
        self, 
        pred: Array,
        gt: Array,
    ) -> Loss:
        pass
# %% ----------------------------------------
class Loss_fn_batch(tp.Protocol):
    def __call__(
        self, 
        params: ParamsDict,
        batch: Pytree,
    ) -> Loss:
        pass