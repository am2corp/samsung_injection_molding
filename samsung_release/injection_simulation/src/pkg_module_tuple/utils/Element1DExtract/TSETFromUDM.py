#%%

import pandas as pd

def udm2pd(udm_path: str) -> pd.Series:

    tset_dataset_block = list()
    save_lines = False

    with open(udm_path, mode='r',encoding='utf-8',errors='ignore') as f:

        for line in f:

            line = line[:-1] # Last character is basically '\n'

            if save_lines and line.startswith('//  Beginning'):
                save_lines=False

            if line.startswith('//  Beginning of tset data set.'):
                save_lines=True

            if save_lines:
                tset_dataset_block.append(line)

    tset_dataset_block = tset_dataset_block[2:] # Remove the description lines
    tset_data =  pd.Series(tset_dataset_block)

    return tset_data

