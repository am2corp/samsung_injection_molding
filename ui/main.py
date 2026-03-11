#%%
import os, sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

file_path = os.path.dirname(__file__)

#%%
sys.path.append(os.path.dirname(file_path))
sys.path.append(f'{os.path.dirname(file_path)}/samsung_release')

from pathlib import Path
from glob import glob

import injection_simulation as ij

import argparse

#%%
import utils
utils.print_welcome_page()
import backend

#%%
if __name__ == '__main__':

    sample_folder = Path(__file__).parent / 'data'
    path_list = utils.load_data_paths(data_dir=sample_folder)
    names = [Path(p).name for p in path_list]

    parser = argparse.ArgumentParser(description='Interface')
    parser.add_argument('-ca', '--compute_accuracy',
                        action='store_true',
                        help='Option to enable Accuracy computation.')
    args = parser.parse_args()

    COMPUTE_ACCURACY = args.compute_accuracy
    if COMPUTE_ACCURACY:
        print(">>> COmpute Accuracy ON <<<")

    while(True):
        print(">> Input select")
        sample_name = utils.select_input_sample(names=names)

        if sample_name == 'Exit':
            break
        if sample_name == 'Reload':
            path_list = utils.load_data_paths(data_dir=sample_folder)
            names = [Path(p).name for p in path_list]
            continue

        print(f"   >Sample selected {sample_name}")
        sample_path = sample_folder.as_posix() + f'/{sample_name}'

        target_names = utils.select_target()

        if 'Back' in target_names:
            continue

        print(f"   >Target selected {target_names} \n")

        if '(Phone) Fill Time' in target_names:
            print(">> Predicting Fill Time ...")
            
            backend.run_phone_filltime(sample_path=sample_path,
                                        create_fig=True,
                                        compute_accuracy=COMPUTE_ACCURACY)
            

        if '(Phone) Deflection' in target_names:
            print("")
            print(">> Predicting Deflection ...")
            
            backend.run_phone_deflection(sample_path=sample_path,
                                        create_fig=True,
                                        compute_accuracy=COMPUTE_ACCURACY)
            

        if '(CoverRear) Fill Time' in target_names:
            print(">> Predicting Fill Time ...")
            
            backend.run_filltime(sample_path=sample_path,
                                        create_fig=True,
                                        compute_accuracy=COMPUTE_ACCURACY)


        if '(CoverRear) Clamp Force' in target_names:
            print("")
            print(">> Predicting ClampForce ...")
            
            backend.run_clampforce(sample_path=sample_path,
                                    create_fig=True,
                                    compute_accuracy=COMPUTE_ACCURACY)

        if '(CoverRear) Flow Front Temp.' in target_names:
            print("")
            print(">> Predicting Flow Front Temperature ...")
            
            backend.run_flowfront(sample_path=sample_path,
                                compute_accuracy=COMPUTE_ACCURACY)

        print("\nHW Status - finish")
        utils.show_hw_usage()  
        print("-"*50)
# %%
