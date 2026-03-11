#%%
import os, sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
sys.path.append('/home/code/samsung_export_release_split/samsung_release')

from FillingTable import FillingTable
import pandas as pd
import numpy as np


from injection_simulation.src import ij_types as ijt

#%%

def mask_from_log(
        time: ijt.Array[ijt.Shape['time']],
        gates: ijt.DataFrame[ijt.Shape['row: gate_idx, col: gate_op']],
        log_file_path: str
) -> ijt.Array[float, ijt.Shape["time gate_idx 1"]]:


    ftable = FillingTable(log_file_path=log_file_path).to_dataframe()
    open_time = ftable[ftable.GateStatus==1].drop_duplicates()
    open_time = open_time[['Time','Status']].set_index('Status').rename(columns={"Time":"Open"})
    close_time = ftable[ftable.GateStatus==-1].drop_duplicates()
    close_time = close_time[['Time','Status']].set_index('Status').rename(columns={'Time':"Close"})
    controller_time = open_time.join(close_time, how='outer')

    time = np.expand_dims(time,axis=0)

    open_onehot = (controller_time[['Open']].values <= time).astype(int)
    close_onehot = (controller_time[['Close']].values <= time).astype(int) * -1

    controller_mask = pd.DataFrame(
        data=open_onehot + close_onehot,
        columns=time.flatten(),
        index=controller_time.index.values
    )


    mask = gates[['ValveGateController']].merge(right=controller_mask,how='left',left_on='ValveGateController',right_index=True)
    mask = mask.drop(columns=['ValveGateController']).values.transpose()[...,np.newaxis]

    return mask
    
#%% Example

log_file_path = '/home/data/samsung/cover_rear_analysisLog/(final)65q60a_cover_egm_(____).sdy/analysis.log'
gates = pd.read_csv('/home/data/samsung/cover_rear_analysisLog/(final)65q60a_cover_egm_(____).sdy/gates.csv')
gates = gates.drop_duplicates('NodeId')
gates = gates.dropna()
gates = gates.sort_values(by = ['Z']).groupby(by=['X','Y']).first().reset_index().drop(columns=['Name'])
# if gates.ValveGateController.dtype == float
gates.ValveGateController = gates.ValveGateController.astype(str)

time = [0.,0.001, 0.005, 1., 1.5, 2., 2.5, 3., 4., 4.5, 5.]

mask = mask_from_log(time=time,
                     gates=gates,
                     log_file_path=log_file_path)

print(mask)