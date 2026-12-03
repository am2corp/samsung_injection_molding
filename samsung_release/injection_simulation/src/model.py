# %% ----------------------------------------
import os

import jax
import jax.numpy as jnp

import pickle
import typing as tp
from tqdm import tqdm
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib as mpl

from optax import squared_error

from injection_simulation.src import ij_types as ijt
from injection_simulation.src.data.dataset import BatchData
from injection_simulation.src.data.dataset_filltime import FilltimeBatchData
from injection_simulation.src.data.dataset_filltime import FlowfrontBatchData
from injection_simulation.src.pkg_module_tuple.DataSet import (
    DataSetPhoneFillTimeFull,
    DataSetClampForceSeq,
    DataSetPhoneDeflection
)
from injection_simulation.src.viz_utils import make_temp_solo_figs, save_figs, make_gif, make_filltime_solo_figs
# %% ----------------------------------------
MODEL_DIR  = "/".join(__file__.split("/")[:-1] + ["serialized_model"])
# %% ----------------------------------------
class Model:
    def __init__(
        self, 
        model_path: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ) -> ijt.TemperatureModel:
        if params_path is not None:
            with open(params_path, "rb") as frb_params:
                self.params = pickle.load(frb_params)
        else:
            self.params = None
        
        with open(model_path, "rb") as frb_model:
            serialized = pickle.load(frb_model)
        
        self.apply = serialized["to_fn"](serialized[model_select])
        self.init = serialized["to_fn"](serialized["init"])
# %% ----------------------------------------
class Predictor(tp.NamedTuple):
    model: ijt.TemperatureModel
    trigger_threshold: float

    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        trigger_threshold: float = 300
    ):
        return Predictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl"),
            trigger_threshold=trigger_threshold
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None,
        trigger_threshold: float = 300
    ):
        return Predictor(
            model=Model(params_path=params_path, model_path=model_path),
            trigger_threshold=trigger_threshold
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn_impl(
        self,
        params: ijt.Pytree,
        node_position: ijt.Array[float, ijt.Shape["1 elem_idx 3"]],
        node_value: ijt.Array[float, ijt.Shape["1 elem_idx 1"]],
        valve_position: ijt.Array[float, ijt.Shape["1 gate_idx 3"]],
        valve_value: ijt.Array[float, ijt.Shape["1 gate_idx 1"]],
        valve_mask: ijt.Array[float, ijt.Shape["1 gate_idx 1"]],
        delta_t: float
    ) -> ijt.Array[float, ijt.Shape["1 elem_idx 1"]]:
        return self.model.apply(
            params=params,
            node_position=node_position,
            node_value=node_value,
            valve_position=valve_position,
            valve_value=valve_value,
            valve_mask=valve_mask,
            delta_t=delta_t
        )
    
    def _apply_fn_for_inference(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        current_temperature: ijt.Array[float, ijt.Shape["1 elem_idx 1"]],
        time_step_idx: int,
        delta_t: float
    ) -> tp.Tuple[
        ijt.Array[float, ijt.Shape["1 elem_idx 1"]],
        ijt.Array[float, ijt.Shape["1 gate_idx 1"]],
    ]:
        valve_mask = batch.valve_masker.check(
            time_step_idx=time_step_idx,
            temperature=current_temperature[0,:,0],
            threshold=self.trigger_threshold * batch.temperature_scale
        )
        pred = self._apply_fn_impl(
            params=params,
            node_position=batch.node_position,
            node_value=current_temperature,
            valve_position=batch.valve_position,
            valve_value=batch.valve_value,
            valve_mask=valve_mask.astype(jnp.int32),
            delta_t=delta_t
        )
        return pred, valve_mask

    def __call__(
        self,
        params: ijt.Pytree,
        batch: BatchData
    ) -> tp.Tuple[
        ijt.Array[float, ijt.Shape["time elem_idx 1"]],
        ijt.Array[float, ijt.Shape["time gate_idx 1"]],
    ]:
        return self.predict(params=params, batch=batch)

    def predict(
        self,
        params: ijt.Pytree,
        batch: BatchData
    ) -> tp.Tuple[
        ijt.Array[float, ijt.Shape["time elem_idx 1"]],
        ijt.Array[float, ijt.Shape["time gate_idx 1"]],
    ]:
        current_temperatue = batch.init_node_value
        pred_list = [current_temperatue]
        mask_list = list()
        rollout = batch.ts.shape[0] - 1
        for i in tqdm(range(rollout),desc="predict",total=rollout):
            current_temperatue, valve_mask = self._apply_fn_for_inference(
                params=params,
                batch=batch,
                current_temperature=current_temperatue,
                time_step_idx=i,
                delta_t=(batch.ts[i+1] - batch.ts[i]),
            )
            pred_list.append(current_temperatue)
            mask_list.append(valve_mask)
        
        mask_list.append(batch.valve_masker.check(
            0,current_temperatue[0,:,0],
            threshold=self.trigger_threshold * batch.temperature_scale,
        ))
        pred = jnp.concatenate(pred_list, axis=0)
        mask = jnp.concatenate(mask_list, axis=0)
        return pred, mask
    
    def predict_to_gif(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        temp_range: tp.Tuple[float, float],
        save_dir: str,
        duration: int = 500
    ) -> tp.Tuple[
        ijt.Array[float, ijt.Shape["time elem_idx 1"]],
        ijt.Array[float, ijt.Shape["time gate_idx 1"]],
    ]:
        os.makedirs(save_dir, exist_ok=True)

        predict, valve_mask = self.predict(params, batch)
        predict = predict / batch.temperature_scale

        figs = make_temp_solo_figs(
            predict=predict, 
            batch=batch, 
            valve_mask=valve_mask, 
            temp_min=temp_range[0], 
            temp_max=temp_range[1]
        )
        save_figs(figs=figs, dir=save_dir)
        print(">> png to gif...")
        make_gif(save_dir=save_dir, output_name="prediction", duration=duration)
        print(">> All Done!")
        return predict, valve_mask

    def _apply_fn_for_train(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        current_temperature: ijt.Array[float, ijt.Shape["1 elem_idx 1"]],
        valve_mask: ijt.Array[float, ijt.Shape["1 gate_idx 1"]],
        delta_t: float
    ) -> ijt.Array[float, ijt.Shape["1 elem_idx 1"]]:

        pred = self._apply_fn_impl(
            params=params,
            node_position=batch.node_position,
            node_value=current_temperature,
            valve_position=batch.valve_position,
            valve_value=batch.valve_value,
            valve_mask=valve_mask,
            delta_t=delta_t
        )
        return pred

    def predict_for_train(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        valve_mask: ijt.Array[float, ijt.Shape["time gate_idx 1"]]
    ) -> ijt.Array[float, ijt.Shape["time elem_idx 1"]]:
        current_temperatue = batch.init_node_value
        pred_list = [current_temperatue]
        rollout = batch.ts.shape[0] - 1
        for i in range(rollout):
            current_temperatue = self._apply_fn_for_train(
                params=params,
                batch=batch,
                current_temperature=current_temperatue,
                valve_mask=valve_mask[i][jnp.newaxis,...],
                delta_t=(batch.ts[i+1] - batch.ts[i]),
            )
            pred_list.append(current_temperatue)
        
        pred = jnp.concatenate(pred_list, axis=0)
        return pred

    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: BatchData,
        valve_mask: ijt.Array[float, ijt.Shape["time gate_idx 1"]],
        mask_scale: float = 0.01,
    ) -> ijt.Array[float, ijt.Shape['']]:
        
        pred = self.predict_for_train(params, batch, valve_mask) # (Tp,N,1)
        gt = batch.gt_temperature # (1,N,Tg)

        gt_val = gt[0,...] # (N,Tg)
        
        pred_val = pred[~batch.is_added_time, :, 0].T # (N,Tg)
        
        mask = jnp.where(gt != 0, 1., 0.) # (N,Tg)
        
        e1 = squared_error(pred_val, gt_val)
        nom = jnp.sum(mask * jnp.abs(pred_val - gt_val))
        den = jnp.sum(mask)
        metric = nom / den
        e1 = jnp.sum(e1 * mask) + mask_scale * jnp.sum(e1 * (1 - mask))
        e = e1

        return e, metric
# %% ----------------------------------------
class FilltimePredictor(tp.NamedTuple):
    model: ijt.FillTimeModel

    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ):
        return FilltimePredictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl", model_select=model_select),
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None
    ):
        return FilltimePredictor(
            model=Model(params_path=params_path, model_path=model_path)
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn(
        self,
        params: ijt.ParamsDict,
        node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]],
        properties: ijt.Array[float, ijt.Shape["batch 1 dim_properties"]],
        gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]],
        density: ijt.Array[float, ijt.Shape["batch density_idx xyzn"]],
        init_dist: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        
        if not init_dist is None:
            return self.model.apply(
            params=params,
            node_position=node_position,
            properties=properties,
            gates=gates,
            density=density,
            init_dist=init_dist
        )
        else:
            return self.model.apply(
                params=params,
                node_position=node_position,
                properties=properties,
                gates=gates,
                density=density
            )
    
    def predict(
        self,
        params: ijt.Pytree,
        batch: FilltimeBatchData,
        post_process:bool = False,
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        pred = self._apply_fn(
            params=params,
            node_position=batch.node_position,
            properties=batch.properties,
            gates=batch.gates,
            density=batch.density,
            init_dist=batch.init_dist,
        )
        if post_process:
            pred = jnp.clip(pred,0,None)
        return pred

    def __call__(
        self,
        params: ijt.Pytree,
        batch: FilltimeBatchData
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        return self.predict(params=params, batch=batch)
    
    def predict_to_gif(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        save_dir: str,
        duration: int = 500
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        os.makedirs(save_dir, exist_ok=True)

        prediction = self.predict(params, batch, post_process=True)
        figs = make_filltime_solo_figs(
            prediction=prediction, 
            batch=batch
        )
        save_figs(figs=figs, dir=save_dir)
        print(">> png to gif...")
        make_gif(save_dir=save_dir, output_name="prediction", duration=duration)
        print(">> All Done!")
        
        return prediction

    def predict_to_figs(
        self,
        params: ijt.Pytree,
        batch: BatchData,
    ) -> tp.List[Figure]:
        prediction = self.predict(params, batch, post_process=True)
        figs = make_filltime_solo_figs(
            prediction=prediction, 
            batch=batch
        )

        return figs

    def predict_to_df(
        self,
        params: ijt.Pytree,
        batch: FilltimeBatchData,
    ) -> pd.DataFrame:
        
        predict = self.predict(params,batch, post_process=True)

        predict_df = pd.DataFrame(data=predict.flatten(),
                    index=batch.node_idx.flatten(),
                    columns=['Value'])
        predict_df.index.name= 'NodeIndex'
        
        return predict_df

    def rel_l2(
        self, 
        pred: ijt.Array[float, ijt.Shape["batch node_idx 1"]],
        gt: ijt.Array[float, ijt.Shape["batch node_idx 1"]]
    ) -> ijt.Array[float, ijt.Shape[""]]:
    
        B = pred.shape[0]
        diff = pred - gt
        diff = diff.reshape(B,-1)
        gt = gt.reshape(B,-1)
        
        num = jnp.linalg.norm(diff, axis=-1)
        den = jnp.linalg.norm(gt, axis=-1)
        err = jnp.mean(num / den)
        
        return err

    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: FilltimeBatchData,
    ) -> ijt.Array[float, ijt.Shape['']]:
        
        pred = self.predict(params, batch) # (b,N,1)
        gt = batch.filltime # (b,N,1)

        return self.rel_l2(pred=pred, gt=gt)
# %% ----------------------------------------
class PhoneFilltimePredictor(tp.NamedTuple):
    model: ijt.PhoneFillTimeModel
    scaler=1e-1

    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ):
        return PhoneFilltimePredictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl", model_select=model_select),
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None
    ):
        return PhoneFilltimePredictor(
            model=Model(params_path=params_path, model_path=model_path)
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn(
        self,
        params: ijt.Pytree,
        runner_dist: ijt.Array[float, ijt.Shape["n_run, 1"]],
        runner_features: ijt.Array[float, ijt.Shape["n_runner, input_dim"]],
        runner_edge_features: ijt.Array[float, ijt.Shape["n_run_edge, input_dim"]],
        runner_senders: ijt.Array[int, ijt.Shape["n_run_edge"]],
        runner_receivers: ijt.Array[int, ijt.Shape["n_run_edge"]],
        
        linker_run_prod_idx: ijt.Array[int, ijt.Shape["n_linker, 2"]],

        properties: ijt.Array[float, ijt.Shape["1, n_prop"]],

        product_linker_features: ijt.Array[float, ijt.Shape["n_prod, feat_dim"]],
        product_coordinates: ijt.Array[float,ijt.Shape['n_prod, xyz']],
        product_distance: ijt.Array[float,ijt.Shape['n_prod, 1']],
        product_senders: ijt.Array[int,ijt.Shape['n_prod_edge']],
        product_receivers: ijt.Array[int,ijt.Shape['n_prod_edge']],
        n2g_receivers: ijt.Array[int,ijt.Shape['n_grid_edge']],
        n2g_senders: ijt.Array[int,ijt.Shape['n_grid_edge']],

        grid_density: ijt.Array[float,ijt.Shape['n_grid, 1']],
        grid_coordinates:ijt.Array[float,ijt.Shape['n_grd, xyz']],
    ) -> tp.Tuple[
        ijt.Array[float,ijt.Shape['n_runner,1']],
        ijt.Array[float,ijt.Shape['n_product,1']]
    ]:
        return self.model.apply(
            params=params,
            runner_dist=runner_dist,
            runner_features=runner_features,
            runner_edge_features=runner_edge_features,
            runner_senders=runner_senders,
            runner_receivers=runner_receivers,
            linker_run_prod_idx=linker_run_prod_idx,
            properties=properties,
            product_linker_features=product_linker_features,
            product_coordinates=product_coordinates,
            product_distance=product_distance,
            product_senders=product_senders,
            product_receivers=product_receivers,
            n2g_receivers=n2g_receivers,
            n2g_senders=n2g_senders,
            grid_density=grid_density,
            grid_coordinates=grid_coordinates
        )

    def _post_process(self,
                    runner_predict:ijt.Array[float,ijt.Shape['n_runner,1']],
                    product_predict:ijt.Array[float,ijt.Shape['n_produact,1']],
                    runner_senders: ijt.Array[int, ijt.Shape["n_run_edge"]],
                    runner_receivers: ijt.Array[int, ijt.Shape["n_run_edge"]]):
        
        product_predict = product_predict * self.scaler

        runner_predict = runner_predict* self.scaler
        n_runner = len(runner_predict)
        self_loop = np.arange(n_runner)
        senders = np.concatenate([runner_senders,self_loop])
        receivers = np.concatenate([runner_receivers,self_loop])
        
        deg = jax.ops.segment_sum(data=jnp.ones_like(senders),
                                    segment_ids=receivers,
                                    num_segments=n_runner)
        deg = jnp.expand_dims(deg,axis=-1)
        for _ in range(15):
            runner_predict = jax.ops.segment_sum(data=runner_predict[senders],
                                    segment_ids=receivers,
                                    num_segments=n_runner)
            runner_predict = runner_predict / deg

        return runner_predict, product_predict

    def predict(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneFillTimeFull,
        run_post_process: bool=True,
    ) -> tp.Tuple[
        ijt.Array[float,ijt.Shape['n_runner,1']],
        ijt.Array[float,ijt.Shape['n_product,1']]
    ]:
        pred = self._apply_fn(
            params=params,
            runner_dist=batch.runner_distance,
            runner_features=batch.runner_features,
            runner_edge_features=batch.runner_edge_features,
            runner_senders=batch.runner_senders,
            runner_receivers=batch.runner_receivers,
            properties=batch.properties,
            linker_run_prod_idx=batch.linker_run_prod_idx,
            product_linker_features=batch.product_linker_features,
            product_coordinates=batch.product_coordinates,
            product_distance=batch.product_distance,
            product_senders=batch.product_senders,
            product_receivers=batch.product_receivers,
            n2g_receivers=batch.grid_id_receivers,
            n2g_senders=batch.product_id_senders,
            grid_density=batch.grid_density,
            grid_coordinates=batch.grid_coordinates,
        )

        # Runner post-processing
        if run_post_process:
            pred = self._post_process(runner_predict=pred[0],
                                product_predict=pred[1],
                                runner_receivers=batch.runner_receivers,
                                runner_senders=batch.runner_senders)

        return pred

    def __call__(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneFillTimeFull
    ) -> tp.Tuple[
        ijt.Array[float,ijt.Shape['n_runner,1']],
        ijt.Array[float,ijt.Shape['n_product,1']]
    ]:
        return self.predict(params=params, batch=batch)
    
    def predict_to_df(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneFillTimeFull,
    ) -> pd.DataFrame:

        predict = np.concatenate(self.predict(params=params,batch=batch),axis=0)
        index = np.concatenate([batch.runner_raw_idx,batch.product_raw_idx],axis=0)

        predict_df = pd.DataFrame(
            data=predict,
            columns=['Value'],
            index=index
        )
        predict_df.index.name='NodeIndex'

        return predict_df

    def predict_to_figs(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneFillTimeFull,
        dt:float = 0.01
    ) -> tp.List[Figure]:
        
        """
            Return list of figures, ready to create an animation.
        """

        fig_ls = list()

        pos = np.concatenate([batch.runner_coordinates,batch.product_coordinates],axis=0)
        prediction = np.concatenate(self.predict(params=params,batch=batch),axis=0)
        camera_view = (90,0,90)
        
        max_t = np.max(prediction)
        N_step = int(max_t//dt) + 1

        cmin = np.percentile(prediction, 1)
        cmax = np.percentile(prediction, 99)

        for i in tqdm(range(N_step),desc="make_fig",total=N_step):

            fig = plt.figure(figsize=(10, 8))
            ax = fig.add_subplot(111, projection='3d')

            ax.axis("off")
            ax.view_init(elev=camera_view[0], azim=camera_view[1], roll=camera_view[2])

            mask = prediction[:,0] <= i * dt
            x, y, z = pos[...,0], pos[...,1], pos[...,2]
            x_m, y_m, z_m = x[mask], y[mask], z[mask]

            scatter = ax.scatter(
                x_m, y_m, z_m, 
                c=prediction[mask,0],
                cmap='turbo',
                s=8,           
                alpha=0.8,
                vmin=cmin,
                vmax=cmax,
            )

            x_min, x_max = np.min(x), np.max(x)
            y_min, y_max = np.min(y), np.max(y)
            z_min, z_max = np.min(z), np.max(z)

            ax.set_xlim((x_min, x_max))
            ax.set_ylim((y_min, y_max))
            ax.set_zlim((z_min, z_max))

            ax.set_aspect("equal")
            fig_ls.append(fig)

            cbar_ticks = np.linspace(cmin, cmax, num=6)
            cbar = fig.colorbar(scatter, pad=0.02, ax=ax,orientation='horizontal',shrink=.5, ticks=cbar_ticks, format='%.3f')
            cbar.set_label('Fill Time (s)')
            
            plt.close()

        return fig_ls

    def mse(
        self, 
        pred: tp.Tuple[ijt.Array[float, ijt.Shape["n_runner 1"]],ijt.Array[float, ijt.Shape["n_product 1"]]],
        gt: tp.Tuple[ijt.Array[float, ijt.Shape["n_runner 1"]],ijt.Array[float, ijt.Shape["n_product 1"]]],
    ) -> ijt.Array[float, ijt.Shape[""]]:
        
        runner_pred, prod_pred = pred     
        
        runner_pred = runner_pred * (1/self.scaler)
        prod_pred = prod_pred * (1/self.scaler)
        runner_gt = gt[0].flatten() * (1/self.scaler)
        prod_gt = gt[1].flatten() * (1/self.scaler)

        runner_loss = jnp.sqrt(jnp.mean(jnp.square(runner_pred.flatten() - runner_gt), axis=-1))
        prod_loss = jnp.sqrt(jnp.mean(jnp.square(prod_pred.flatten() - prod_gt),axis=-1))

        return runner_loss + prod_loss

    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: DataSetPhoneFillTimeFull,
    ) -> ijt.Array[float, ijt.Shape['']]:
        
        pred = self._apply_fn(
            params=params,
            runner_dist=batch.runner_distance,
            runner_features=batch.runner_features,
            runner_edge_features=batch.runner_edge_features,
            runner_senders=batch.runner_senders,
            runner_receivers=batch.runner_receivers,
            properties=batch.properties,
            linker_run_prod_idx=batch.linker_run_prod_idx,
            product_linker_features=batch.product_linker_features,
            product_coordinates=batch.product_coordinates,
            product_distance=batch.product_distance,
            product_senders=batch.product_senders,
            product_receivers=batch.product_receivers,
            n2g_receivers=batch.grid_id_receivers,
            n2g_senders=batch.product_id_senders,
            grid_density=batch.grid_density,
            grid_coordinates=batch.grid_coordinates,
        )

        gt = (batch.runner_filltime, batch.product_filltime)

        return self.mse(pred=pred,gt=gt)
# %% ----------------------------------------
class ClampforcePredictor(tp.NamedTuple):
    model: ijt.ClampforceModel
    scaler = 1e3
    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ):
        return ClampforcePredictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl", model_select=model_select),
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None
    ):
        return ClampforcePredictor(
            model=Model(params_path=params_path, model_path=model_path)
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn(
        self,
        params: ijt.Pytree,
        node_thickness: ijt.Array[float, ijt.Shape["n_nodes, 1"]],
        node_gate_id: ijt.Array[int, ijt.Shape["n_node"]],
        gate_coord: ijt.Array[float, ijt.Shape["n_gate, xy"]],
        gate_init_state: ijt.Array[int, ijt.Shape["n_gate, 1"]],
        gate_area: ijt.Array[float, ijt.Shape["n_gate, 1"]],
        gate_last2bound: ijt.Array[float, ijt.Shape["n_gates, 3"]],
        gate_times: ijt.Array[float, ijt.Shape["ts, n_gates, 2"]],
        gate_init_id: ijt.Array[int, ijt.Shape["n_gate"]],
        properties: ijt.Array[float, ijt.Shape["1, n_prop"]],
    ) -> ijt.Array[float,ijt.Shape['ts, 1']]:
        return self.model.apply(
            params=params,
            node_thickness=node_thickness,
            node_gate_id=node_gate_id,
            gate_coord=gate_coord,
            gate_init_state=gate_init_state,
            gate_area=gate_area,
            gate_times=gate_times,
            gate_last2bound = gate_last2bound,
            gate_init_id=gate_init_id,
            properties=properties
        )
    
    def predict(
        self,
        params: ijt.Pytree,
        batch: DataSetClampForceSeq,
    ) -> ijt.Array[float, ijt.Shape["ts, 1"]]:
        pred = self._apply_fn(
            params=params,
            node_thickness=batch.node_thickness,
            node_gate_id=batch.node2gate_idx,
            gate_coord=batch.gate_coordinates,
            gate_init_state=batch.gate_init_state,
            gate_area=batch.gate_area,
            gate_times=batch.gate_times,
            gate_last2bound = batch.gate_last2bound,
            gate_init_id=batch.gate_init_idx,
            properties=batch.properties
        )
        return pred * self.scaler

    def __call__(
        self,
        params: ijt.Pytree,
        batch: DataSetClampForceSeq
    ) -> ijt.Array[float, ijt.Shape["ts, 1"]]:
        return self.predict(params=params, batch=batch)
    
    def predict_max_clampforce(self,
        params: ijt.Pytree,
        batch: DataSetClampForceSeq) -> tp.Tuple[float,float]:

        clampforces = self.predict(params=params,batch=batch).flatten()
        max_id = np.argmax(clampforces)
        return clampforces[max_id], batch.timestamp[max_id]

    def predict_to_df(self,
                    params:ijt.Pytree,
                    batch:DataSetClampForceSeq) -> ijt.DataFrame:
        
        clampforce_predict = self.predict(params=params,
                        batch=batch)

        clampforce_df = pd.DataFrame(data=clampforce_predict,
                            columns=['Value'],
                            index=batch.timestamp
                            )
        clampforce_df.index.name='Time'

        return clampforce_df
    
    def predict_to_fig(self,
                    params:ijt.Pytree,
                    batch:DataSetClampForceSeq) -> Figure:

        predict = self.predict(params=params,batch=batch)

        fig,ax = plt.subplots()

        ax.plot(batch.timestamp,predict.flatten(),'-o')
        ax.set_xlim(0,10)
        ax.set_title('Clamp Force Prediction')
        ax.set_ylabel('Clamp Force (T)')
        ax.set_xlabel('Time (s)')

        return fig

    def mse_max_penalty(
        self, 
        pred: ijt.Array[float, ijt.Shape["ts 1"]],
        gt: ijt.Array[float, ijt.Shape["ts 1"]],
        is_trainable: ijt.Array[int,ijt.Shape['ts']],
        beta: float=2.,
    ) -> ijt.Array[float, ijt.Shape[""]]:
        
        pred = pred.flatten() * (1/self.scaler)
        gt = gt.flatten() * (1/self.scaler)

        error = jnp.square(is_trainable*(pred-gt))
        n_trainable = is_trainable.sum()

        loss = jnp.sqrt(jnp.sum(jnp.square(error)) / n_trainable)

        max_id = jnp.argmax(gt)
        gt_max = gt[max_id]
        predict_max = pred[max_id]
        loss_max = jnp.abs(gt_max - predict_max)

        return loss + beta*loss_max

    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: DataSetClampForceSeq,
    ) -> ijt.Array[float, ijt.Shape['']]:
        
        pred = self.predict(
            params=params,
            batch=batch,
        )

        return self.mse_max_penalty(
            pred=pred,
            gt=batch.clampforce_seq,
            is_trainable=batch.clampforce_is_trainable
        )
# %% ----------------------------------------
class PhoneDeflectionPredictor(tp.NamedTuple):
    model: ijt.PhoneDeflectionModel
    scaler = 1e-4
    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ):
        return PhoneDeflectionPredictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl", model_select=model_select),
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None
    ):
        return PhoneDeflectionPredictor(
            model=Model(params_path=params_path, model_path=model_path)
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn(
        self,
        params: ijt.Pytree,
        coordinates: ijt.Array[float, ijt.Shape["n_nodes, xyz"]],
        distance: ijt.Array[float, ijt.Shape["n_nodes"]],
        senders: ijt.Array[int, ijt.Shape["n_edges"]],
        receivers: ijt.Array[int, ijt.Shape["n_edges"]],
        n2g_receivers: ijt.Array[int, ijt.Shape["n2g_edges"]],
        n2g_senders: ijt.Array[int,ijt.Shape['n2g_edges']],
        grid_density: ijt.Array[float,ijt.Shape['n_grid']],
        grid_coordinates:ijt.Array[float,ijt.Shape['n_grid, xyz']],
        properties: ijt.Array[float,ijt.Shape['1, n_prop']]
    ) -> ijt.Array[float, ijt.Shape["n_nodes, xyz"]]:
        return self.model.apply(
            params=params,
            coordinates=coordinates,
            distance=distance,
            senders=senders,
            receivers=receivers,
            n2g_receivers=n2g_receivers,
            n2g_senders=n2g_senders,
            grid_density=grid_density,
            grid_coordinates=grid_coordinates,
            properties=properties,
        )
    
    def predict(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneDeflection,
    ) -> ijt.Array[float, ijt.Shape["n_nodes, xyz"]]:
        pred = self._apply_fn(
            params=params,
            coordinates=batch.node_coordinates,
            distance=batch.node_distance,
            senders=batch.senders,
            receivers=batch.receivers,
            n2g_receivers=batch.grid_id_receivers,
            n2g_senders=batch.product_id_senders,
            grid_density=batch.grid_density,
            grid_coordinates=batch.grid_coordinates,
            properties=batch.properties,
        )
        return pred * self.scaler

    def predict_to_df(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneDeflection,
    ) -> pd.DataFrame:

        # [PATCH fix_y_direction_deflection] predictions are in the preprocessed axes: [x, y]_processed = T @ [x, y]_original.
        pred = np.array(self.predict(params=params,batch=batch))
        index = batch.node_raw_idx

        # Bring X, Y back to the original axes (T is a rotation, so T^-1 = T^T; in row form: v @ T).
        xy_transform = getattr(batch, 'xy_transform', None)
        if xy_transform is not None:
            pred[:, :2] = pred[:, :2] @ np.asarray(xy_transform)

        pred_df = pd.DataFrame(data=pred,
                    index=index,
                    columns=['X','Y','Z'])
        pred_df.index.name='NodeIndex'

        return pred_df

    def predict_to_figs(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneDeflection,
    ) -> tp.Tuple[Figure,Figure,Figure,Figure]:

        """
            Returnin 4 figures:
            - Deflection for each node in 3D axes (X,Y,Z)
            - Deflection overall effect (norm on X,Y,Z)
        """

        pred = self.predict(params=params,batch=batch) * 1e3

        coord = batch.node_coordinates

        norm = np.linalg.norm(pred,axis=-1)       

        fig_x = self._plot_figure(
            coord=coord,
            value=pred[:,0],
        )

        fig_y = self._plot_figure(
            coord=coord,
            value=pred[:,1],
        )

        fig_z = self._plot_figure(
            coord=coord,
            value=pred[:,2],
        )

        fig_norm = self._plot_figure(
            coord=batch.node_coordinates,
            value=norm,
        )

        return fig_x,fig_y,fig_z,fig_norm

    def _plot_figure(self,
                coord: ijt.Array[float,ijt.Shape['n_nodes ,xyz']],
                value: ijt.Array[float,ijt.Shape['n_nodes, 1']],
                cmin:float=None,
                cmax:float=None,
                view_elev:float=90,
                view_azim:float=-90
                ) -> Figure:

        fig = plt.figure(figsize=(10, 8))
            
        ax = fig.add_subplot(111, projection='3d')

        scatter = ax.scatter(coord[:,0], coord[:,1], coord[:,2], 
                            c=value.flatten(), 
                            cmap='turbo',
                            s=5,           
                            alpha=0.8,
                            vmin=cmin,
                            vmax=cmax,
                            )

        ax.set_aspect('equal')
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.fill = False
        ax.yaxis.pane.fill = False
        ax.zaxis.pane.fill = False
        ax.view_init(elev=view_elev, azim=view_azim)


        cbar = fig.colorbar(scatter, pad=0.02, ax=ax,orientation='horizontal',shrink=.5)
        cbar.set_label('Deflection (mm)')
        cbar_ax = cbar.ax
        max_val_str = f'Max={np.max(value):.3f}'
        min_val_str = f'Min={np.min(value):.3f}'

        cbar_ax.text(
            x=0.9,
            y=1.5,
            s=max_val_str,
            transform=cbar_ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
        )

        cbar_ax.text(
            x=0.1,
            y=1.5,
            s=min_val_str,
            transform=cbar_ax.transAxes,
            ha='center',
            va='center',
            fontsize=10,
        )

        plt.close()

        return fig

    def __call__(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneDeflection
    ) -> ijt.Array[float, ijt.Shape["n_nodes, xyz"]]:
        return self.predict(params=params, batch=batch)
    
    def predict_to_gif(
        self,
        params: ijt.Pytree,
        batch: DataSetPhoneDeflection,
        save_dir: str,
        duration: int = 500
    ) -> ijt.Array[float, ijt.Shape["n_nodes, xyz"]]:
        pass

    def norm_diff(
        self, 
        pred: ijt.Array[float, ijt.Shape["n_nodex xyz"]],
        gt: ijt.Array[float, ijt.Shape["n_nodex xyz"]]
    ) -> ijt.Array[float, ijt.Shape[""]]:
        
        pred = pred * (1/self.scaler)
        gt = gt * (1/self.scaler)
        loss = jnp.mean(jnp.linalg.norm(gt - pred, axis=-1))

        return loss


    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: DataSetPhoneDeflection,
    ) -> ijt.Array[float, ijt.Shape['']]:
        

        pred = self.predict(params,batch)
        gt = batch.node_deflection 

        return self.norm_diff(pred=pred,gt=gt)
# %% ----------------------------------------
class FlowfrontPredictor(tp.NamedTuple):
    model: ijt.FlowfrontModel

    @classmethod
    def from_name(
        cls, 
        model_name: str,
        params_path: tp.Optional[str] = None,
        model_select: tp.Literal[
            "bytearray", 
            "bytearray_for_train_2000", 
            "bytearray_for_train_10000"
        ] = "bytearray"
    ):
        return FlowfrontPredictor(
            model=Model(params_path=params_path, model_path=f"{MODEL_DIR}/{model_name}.pkl", model_select=model_select),
        )

    @classmethod
    def from_path(
        cls, 
        model_path: str,
        params_path: tp.Optional[str] = None
    ):
        return FlowfrontPredictor(
            model=Model(params_path=params_path, model_path=model_path)
        )

    @jax.tree_util.Partial(jax.jit, static_argnames="self")
    def _apply_fn(
        self,
        params: ijt.ParamsDict,
        node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]],
        properties: ijt.Array[float, ijt.Shape["batch 1 dim_properties"]],
        gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]],
        density: ijt.Array[float, ijt.Shape["batch density_idx xyzn"]],
        init_dist: tp.Optional[ijt.Array[float, ijt.Shape["batch node_idx 1"]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        
        if not init_dist is None:
            return self.model.apply(
            params=params,
            node_position=node_position,
            properties=properties,
            gates=gates,
            density=density,
            init_dist=init_dist
        )
        else:
            return self.model.apply(
                params=params,
                node_position=node_position,
                properties=properties,
                gates=gates,
                density=density
            )
    
    def predict(
        self,
        params: ijt.Pytree,
        batch: FilltimeBatchData,
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        pred = self._apply_fn(
            params=params,
            node_position=batch.node_position,
            properties=batch.properties,
            gates=batch.gates,
            density=batch.density,
            # init_dist=batch.init_dist,
        )
        return pred
    
    def predict_to_df(
        self,
        params: ijt.Pytree,
        batch: FlowfrontBatchData,
    ) -> pd.DataFrame:
        
        predict=self.predict(params,batch)[0]
        predict_df = pd.DataFrame(data=predict,
                    columns=['Value'],
                    index=batch.node_idx.flatten(),)

        predict_df.index.name='NodeIndex'

        return predict_df

    def __call__(
        self,
        params: ijt.Pytree,
        batch: FlowfrontBatchData
    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:
        return self.predict(params=params, batch=batch)
    
    def predict_to_fig(
        self,
        params: ijt.Pytree,
        batch: BatchData,
        view: tuple = (90,0,90),
    ) -> Figure:
        
        coord = batch.node_position[0]
        x = coord[:,0]
        y = coord[:,1]
        z = coord[:,2]
        prediction = self.predict(params,batch)

        fig= plt.figure(figsize=(20,20))
        ax = fig.add_subplot(111, projection='3d')
        ax.view_init(elev=view[0], azim=view[1], roll=view[2])

        vmin = np.percentile(prediction, 1)
        vmax = np.percentile(prediction, 99)

        cmap = mpl.cm.turbo
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
        sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)

        scatter = ax.scatter(x,y,z,
                            c=prediction.flatten(), 
                            cmap='turbo',
                            s=5,           
                            alpha=0.8,
                            vmin=vmin,
                            vmax=vmax,
                            )
        
        x_min, x_max = np.min(x), np.max(x)
        y_min, y_max = np.min(y), np.max(y)
        z_min, z_max = np.min(z), np.max(z)

        ax.set_xlim((x_min, x_max))
        ax.set_ylim((y_min, y_max))
        ax.set_zlim((z_min, z_max))
        ax.axis("off")
        ax.set_aspect("equal")

        cbar = fig.colorbar(sm,ax=ax,orientation='horizontal', fraction=0.046, pad=0.04, aspect=10)
        cbar.ax.tick_params(labelsize=23)  # tick label size
        cbar.set_label('Temperature', fontsize=25)

        plt.close()

        return fig

    def rel_l2(
        self, 
        pred: ijt.Array[float, ijt.Shape["batch node_idx 1"]],
        gt: ijt.Array[float, ijt.Shape["batch node_idx 1"]]
    ) -> ijt.Array[float, ijt.Shape[""]]:
    
        B = pred.shape[0]
        diff = pred - gt
        diff = diff.reshape(B,-1)
        gt = gt.reshape(B,-1)
        
        num = jnp.linalg.norm(diff, axis=-1)
        den = jnp.linalg.norm(gt, axis=-1)
        err = jnp.mean(num / den)
        
        return err

    def loss_fn(
        self,
        params: ijt.ParamsDict,
        batch: FlowfrontBatchData,
    ) -> ijt.Array[float, ijt.Shape['']]:
        
        pred = self.predict(params, batch) # (b,N,1)
        pred = (pred - 360)/200 # Scaling to speed up training
        gt = batch.temperature # (b,N,1)

        return self.rel_l2(pred=pred, gt=gt)