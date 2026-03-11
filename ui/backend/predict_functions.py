#%%
import os, sys

import time

from pathlib import Path

import numpy as np

import pandas as pd

#%%
from ui import utils

from . import predict_phone_filltime as ppf
from . import predict_phone_deflection as ppd
from . import predict_cover_rear_clampforce as pcc
from . import predict_cover_rear_filltime as pcf
from . import predict_cover_rear_flowfront as pcff

#%%
import os, sys

file_path = os.path.dirname(__file__)
RESULT_DIR = f'{os.path.dirname(file_path)}/results'

#%%
def run_phone_filltime(sample_path:str,
                        create_fig:bool=False,
                        compute_accuracy:bool=False):
    
    sample_name = Path(sample_path).name
    save_dir = f"{RESULT_DIR}/{sample_name}"
    os.makedirs(save_dir,exist_ok=True)

    time_total = time.time()

    with utils.timer("Loading Files"):
        batch = ppf.load_data(sample_path=sample_path,
                            load_filltime=compute_accuracy)

    with utils.timer("Inferring"):
        predict = ppf.predict(batch=batch,
                            save_path=f"{save_dir}/filltime_predict.csv")

    ft_gt_file = sample_path + '/filltime.csv' 
    if os.path.exists(ft_gt_file) and compute_accuracy:
        accu = ppf.compute_accuracy(batch=batch,
                                    predict=predict)
        print(f"    > Fill Time prediction accuracy: {accu*100:.4f}%")

    with utils.timer("Creating gif...",use_tqdm=True):       
        ppf.creat_gif(save_path=f"{save_dir}/phone_filltime.gif",
                        batch=batch,
                        predict=predict)

    if create_fig:
        with utils.timer("Creating Snapshot",use_tqdm=True):
            coord_combine = np.concatenate([batch.runner_coordinates,batch.product_coordinates])
            predict_combine = np.concatenate(predict)
            fig = ppf.plot_figure(coord=coord_combine,
                                    filltime=predict_combine)
            
            fig.savefig(f'{save_dir}/phone_filltime.png')

    print(f"Total Time: {time.time() - time_total:.2f} s")

def run_phone_deflection(sample_path:str,
                        create_fig:bool = False,
                        compute_accuracy:bool=False):
    
    sample_name = Path(sample_path).name
    save_dir = f"{RESULT_DIR}/{sample_name}"
    os.makedirs(save_dir,exist_ok=True)

    time_total = time.time()

    with utils.timer("Loading Files"):
        batch = ppd.load_data(sample_path=sample_path,
                            load_deflection=compute_accuracy)

    with utils.timer("Inferring"):
        predict = ppd.predict(batch=batch,
                            save_path=f"{save_dir}/deflection_predict.csv")

    gt_file = sample_path + '/deflection.csv' 
    if os.path.exists(gt_file) and compute_accuracy:
        accu = ppd.compute_accuracy(batch=batch,
                                    predict=predict)
        print(f"    > Deflection prediction accuracy: {accu*100:.4f}%")

    if create_fig:
        with utils.timer("Creating Snapshots",use_tqdm=True):
            fig = ppd.plot_norm(coord=batch.node_coordinates,
                                deflection=predict)
            fig.savefig(f'{save_dir}/phone_deflection_norm.png')

            fig = ppd.plot_x_def(coord=batch.node_coordinates,
                                deflection=predict)
            fig.savefig(f'{save_dir}/phone_deflection_X.png')

            fig = ppd.plot_y_def(coord=batch.node_coordinates,
                                deflection=predict)
            fig.savefig(f'{save_dir}/phone_deflection_Y.png')

            fig = ppd.plot_z_def(coord=batch.node_coordinates,
                                deflection=predict)
            fig.savefig(f'{save_dir}/phone_deflection_Z.png')

    print(f"Total Time: {time.time() - time_total:.2f} s")

# #%%
def run_filltime(sample_path:str,
                compute_accuracy:bool,
                create_fig:bool = False):

    sample_name = Path(sample_path).name
    save_dir = f"{RESULT_DIR}/{sample_name}"
    os.makedirs(save_dir,exist_ok=True)

    time_total = time.time()

    with utils.timer("Loading Files"):
        batch = pcf.load_data(sample_path=sample_path,
                            load_filltime=compute_accuracy)

    with utils.timer("Inferring"):
        predict = pcf.predict(batch=batch,save_path=f"{save_dir}/filltime_predict.csv")

    gt_file = sample_path + '/filltime.csv' 
    if os.path.exists(gt_file) and compute_accuracy:
        accu = pcf.compute_accuracy(batch=batch,
                                    predict=predict)
        print(f"    > Fill Time prediction accuracy: {accu*100:.4f}%")

    if create_fig:
        with utils.timer("Creating visualization",use_tqdm=True):
            pcf.creat_gif(predict=predict,
                        batch=batch,
                        save_path=f'{save_dir}/cover_rear_filltime.gif')
            fig = pcf.get_last_fig(predict=predict,
                        batch=batch)
            fig.savefig(f'{save_dir}/cover_rear_filltime.png')

    print(f"Total Time: {time.time() - time_total:.2f} s")

#%%
def run_clampforce(sample_path:str,
                    compute_accuracy:bool=False,
                    create_fig:bool=False):

    sample_name = Path(sample_path).name
    save_dir = f"{RESULT_DIR}/{sample_name}"
    os.makedirs(save_dir,exist_ok=True)

    time_total = time.time()

    with utils.timer("Loading Files"):
        batch = pcc.load_data(sample_path=sample_path,
                            load_clampforce=compute_accuracy)

    with utils.timer("Inferring"):
        predict = pcc.predict_max(batch=batch)
        pcc.save_prediction_profile(batch=batch,save_path=f'{save_dir}/clampforce_profile_predict.csv')
        print(f"    > Max Clamp Force predicted: {predict:.1f} T")

    if create_fig:
        with utils.timer("Plotting clampforce profile"):
            fig = pcc.plot_clampforce_profile(batch=batch)
            fig.savefig(f"{save_dir}/clampforce.png")

    cf_gt_file = sample_path + '/clampforce.csv'
    if os.path.exists(cf_gt_file) and compute_accuracy:
        print("Computing Accuracy")
        accu_max = pcc.compute_accuracy(max_predict=predict,batch=batch)
        print(f"    > ClampForce Max accuracy: {accu_max*100:.4f}%")


    print(f"Total Time: {time.time() - time_total:.2f} s")

#%%
def run_flowfront(sample_path:str,
                    compute_accuracy:bool=False):

    sample_name = Path(sample_path).name
    save_dir = f"{RESULT_DIR}/{sample_name}"
    os.makedirs(save_dir,exist_ok=True)

    time_total = time.time()

    with utils.timer("Loading Files"):
        batch = pcff.load_data(sample_path=sample_path,load_flowfront=compute_accuracy)

    with utils.timer("Inferring"):
        predict = pcff.predict(batch=batch,
                            save_path=f'{save_dir}/flowfront_temp_predict.csv')

    gt_file = sample_path + '/temperature_flowfront.csv'
    if os.path.exists(gt_file) and compute_accuracy:
        print("Computing Accuracy")
        accu = pcff.compute_accuracy(predict=predict,batch=batch)
        print(f"    > FlorFront Temp. Accuracy: {accu*100:.4f}%")

    with utils.timer("Creating snapshot"):
        fig = pcff.plot_flowrfront(coord=batch.node_position[0],
                            value=predict)
        fig.savefig(f'{save_dir}/cover_rear_flowfront.png')

    print(f"Total Time: {time.time() - time_total:.2f} s")