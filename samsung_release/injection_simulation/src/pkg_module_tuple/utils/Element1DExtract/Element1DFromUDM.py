import numpy as np
import pandas as pd
import re


def _extract_line(line:str
                ) -> np.ndarray:
    """

        Extract element1d information from a single line of UDM file

    Args:
        line (str): single line of a udm file

    Returns:
        np.ndarray: 1D array containting ElementIndex, Tset, Tcode, Node1_idx, Node2_idx
    """
    res = ''

    if line[:4] == '1DET':
        res = re.findall(r"\{(.*?)\}", line)[0]
        res = res.split(' ')
        res = np.array([res[0],res[6],res[7],res[-2],res[-1]],dtype=int)

    return res

def udm2pd(udm_path:str
) -> pd.DataFrame:

    data_blocks = list()
    save_lines = False
    element_1d_df = pd.DataFrame()

    with open(udm_path, mode='r',encoding='utf-8',errors='ignore') as f:

        for line in f:

            line = line[:-1] # Last character is basically '\n'

            if save_lines and line.startswith('//  Beginning'):
                save_lines=False

            if line.startswith('//  Beginning of 1D element data set.'):
                save_lines=True

            if save_lines:
                data_blocks.append(_extract_line(line))

    if len(data_blocks) >0:

        data_blocks = np.concatenate([data_blocks[4:]],axis=-1) # Remove the description lines
        element_1d_df = pd.DataFrame(data=data_blocks[:,1:],
                                    columns=['TsetType', 'TsetLabel', 'Node1', 'Node2'],
                                    index = data_blocks[:,0])
        element_1d_df.index.name = 'ElementIndex'

    return element_1d_df