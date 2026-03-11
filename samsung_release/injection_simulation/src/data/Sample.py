import os
import pandas as pd
import numpy as np

import warnings

from typing import Tuple
from jaxtyping import Float, Array, Bool

from injection_simulation.src.data.Masker import Masker


class Sample():
    sample_dir: str
    log_path: str = None

    def __init__(self,sample_dir: str,
                 log_path: str = None
                 ):

        self.sample_dir = sample_dir
        self.log_path = log_path
        if not (os.path.isdir(self.sample_dir)) :
            warnings.warn("Sample directory doesn't exist" + {sample_dir})

        if not (os.path.isfile(self.log_path)):
            warnings.warn("Log file doesn't exist" + {sample_dir})

        # Loading
        self.name = self.sample_dir.split('/')[-1]
        self.temperature = self.load_temperature()
        self.position = self.load_position()
        self.adjust_pos_temp()

        # Load and compute gate/valve information with time steps
        masker = Masker(sample_dir=sample_dir,
                        log_path=log_path,
                        temperature=self.temperature)
        self.log_file_sanity_check(masker=masker)
        self.gates = masker.gates
        self.mask, self.is_oc_time = masker.get_mask()
        self.ts = masker.ts

        # Update temperature to match with time step
        self.temperature = masker.align_temperature()

        self.sanity_check()

    def load_temperature(self) -> pd.DataFrame:

        temperature = pd.read_csv(self.sample_dir + '/temperature.csv',
                          index_col=1).pivot_table(values = 'Value', 
                                                    columns= 'Time',
                                                    index = 'NodeIndex')
        
        temperature.columns = temperature.columns.values.round(3)
        temperature.index = temperature.index.str.replace("N","").astype(int)
        temperature = temperature.loc[:,~temperature.columns.duplicated()].copy() # Rounding might produce duplicated column
        
        return temperature
    
    def replace_values(self,
                       values:      Float[Array,"N C"],
                       kv_table:    Float[Array,"N 2"]):
        
        shape = values.shape
        new_vals = values.flatten()
        for k,v in kv_table:
            new_vals[new_vals==k] = v

        return new_vals.reshape(shape)

    def load_position(self) -> pd.DataFrame:
        # First reset position index to avoid empty nodes
        coord = pd.read_csv(self.sample_dir + '/coordinates.csv',index_col=0).sort_index()
        kv_table = np.vstack([coord.index,np.arange(len(coord))]).T

        # Load triangle and keep only elements having 3 nodes
        triangle = pd.read_csv(self.sample_dir + '/edges.csv', index_col=0).sort_index()

        triangle = triangle.iloc[:,:3]
        available_tri = np.isin(triangle.values,coord.index).all(axis=1)
        triangle = triangle[available_tri]
        element_index = triangle.index

        # Replace with new index
        triangle = self.replace_values(triangle.values,kv_table)
        triangle_pos = coord[['X','Y','Z']].values[triangle].mean(axis=1)

        return pd.DataFrame(triangle_pos,index=element_index,columns=[['X','Y','Z']])
    
    def adjust_pos_temp(self) -> None:
        # common_indx = np.intersect1d(self.temperature.index,self.position.index)
        # self.temperature = self.temperature.loc[common_indx]
        # self.position = self.position.loc[common_indx]

        position, temperature = self.position, self.temperature
        temperature = temperature[np.isin(temperature.index,position.index)]
        add_index = np.setdiff1d(position.index,temperature.index)
        add_temp = pd.DataFrame(data=np.nan * np.ones(shape=(len(add_index), temperature.shape[1])),
                                columns = temperature.columns,
                                index = add_index)
        self.temperature = pd.concat([temperature,add_temp]).sort_index()


    def log_file_sanity_check(self,masker: Masker) -> None:

        if (masker.open_close.shape[1] == 0):
            print("No open/close information in log files")

    def sanity_check(self) -> None:
        node_number =  (self.temperature.shape[0] == self.position.shape[0])
        gate_number = (self.gates.shape[0] == self.mask.shape[0])
        time_steps = (self.is_oc_time.shape[0] == self.ts.shape[0]) & (self.temperature.shape[1] == self.ts.shape[0])
        if not node_number:
            warnings.warn("Temperature/Position nodes mismatch")
        if not gate_number:
            warnings.warn("Gate/Mask number mismatch")
        if not time_steps:
            warnings.warn("OpenCloseTime_Indicator/TimeSteps/TemperatureTimesteps mismatch")

    def __str__(self) -> str:
        info = f'name: {self.name} \
        \nposition: {self.position.shape} \
        \ngates: {self.gates.shape} \
        \nts: {self.ts.shape} \
        \ntemperature: {self.temperature.shape} \
        \nmask: {self.mask.shape} \
        \nis_oc_time: {self.is_oc_time.shape}'
        return info
    
    def __repr__(self) -> str:
        return self.__str__()