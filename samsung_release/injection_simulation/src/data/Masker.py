#%%
import warnings

import numpy as np
import pandas as pd

from typing import Tuple, Optional

from jaxtyping import Float, Array

from .FillingTable import FillingTable

#%%

class Masker():
    
    def __init__(self,
                 sample_dir: str,
                 log_path: str,
                 temperature: pd.DataFrame):
        
        self.sample_dir = sample_dir
        self.log_path = log_path

        # Loading
        self.gates = self.load_valve_gate()
        self.ftable = self.load_filling_table()
        self.temperature = temperature #self.load_temperature() if temperature is None else temperature

        self.open_close = self.get_valve_open_close()
        self.ts = self.make_ts()

    # def load_temperature(self) -> pd.DataFrame:

    #     temperature = pd.read_csv(self.sample_dir + '/temperature.csv',
    #                       index_col=1).pivot_table(values = 'Value', 
    #                                                 columns= 'Time',
    #                                                 index = 'NodeIndex')
        
    #     temperature.columns = temperature.columns.values.round(3)
    #     temperature.index = temperature.index.str.replace("N","").astype(int)
    #     return temperature

    def load_valve_gate(self) -> pd.DataFrame:

        valves = pd.read_csv(self.sample_dir + '/valve_gate_controllers.csv')
        gates = pd.read_csv(self.sample_dir + '/gates.csv',dtype={'ValveGateController':'O'})

        gates = gates.drop_duplicates('NodeId')
        gates = gates.dropna()
        gates = gates.sort_values(by = ['Z']).groupby(by=['X','Y']).first().reset_index().drop(columns=['Name'])
        # if gates.ValveGateController.dtype == float
        gates.ValveGateController = gates.ValveGateController.astype(str)

        valves.Name = valves.Name.astype(str)
        
        if (valves.shape[0] ==1 & (gates.ValveGateController == 'nan').all()):
            valves.Name = 'default'
            gates.ValveGateController = 'default'

        if (gates.ValveGateController == 'None').any():
            is_default = np.isin(valves.Name,gates.ValveGateController,invert=True)
            if (is_default.sum() == 1):
                valves.loc[is_default,'Name'] = 'default'
                gates.loc[gates.ValveGateController == 'None',"ValveGateController"] = 'default'

        gates = gates.merge(valves,how='left', left_on='ValveGateController',right_on='Name').drop(columns=['Name','Type','VelocityVsDistanceIncrement','DistanceIncrement','Velocity','PinStroke','PinNominalDiameter','DelayTime'])
        gates.set_index(keys='NodeId',inplace=True)
        gates.sort_index(inplace=True)

        return gates
    
    def load_filling_table(self) -> pd.DataFrame:
        return FillingTable(log_file_path=self.log_path).to_dataframe()

    def get_valve_open_close(self) -> pd.DataFrame:
        
        open_close = self.ftable.pivot_table(values='GateStatus', columns='Time', index='Status').fillna(0).astype(int)

        return open_close

    def get_fill_time(self) -> float:

        last_line = self.ftable.iloc[-1]
        fill_time = last_line.Time.item()
        is_filled = self.ftable.Status == 'Filled'
        if is_filled.any():
            fill_time = self.ftable[is_filled].Time.item()
        else:
            warnings.warn(f"Unavailable FillTime in log table. Last time step is taken as the fill time. T={fill_time}s Fill%={last_line.Volum}%")

        return fill_time

    def make_ts(self) -> Float[Array,'T']:
        """
            Create time steps including temperature time steps until the filling + open/close times
        """

        open_close = self.open_close
        fill_time = self.get_fill_time()

        ts = self.temperature.columns
        ts = ts[ts<fill_time]

        ts = np.concatenate([ts,open_close.columns])
        ts = np.unique(ts) # Sort and keep unique ts

        return ts

    def align_temperature(self) -> pd.DataFrame:
        assert hasattr(self,'ts'), "Time Stpe is required to align temperature"

        temperature = self.temperature
        add_ts = np.setdiff1d(self.ts, temperature.columns)
        temperature[add_ts] = np.nan
        temperature = temperature.sort_index(axis=1)
        temperature = temperature.loc[:,temperature.columns <= self.ts.max()]

        return temperature
    
    def get_mask(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        open_close = self.open_close
        oc_times = self.open_close.columns
        add_ts = np.setdiff1d(self.ts, oc_times)
        open_close.loc[:,add_ts] = 0
        open_close = open_close.sort_index(axis=1)

        mask = open_close.cumsum(axis=1)
        is_oc_time = np.isin(mask.columns,oc_times)

        # Checking availables valve names
        gate_names = self.gates.ValveGateController
        name_match = np.isin(self.gates.ValveGateController,mask.index,invert=True)
        if name_match.any():
            missing_names = self.gates.ValveGateController[name_match].unique()
            warnings.warn(f"Missing Valve [{missing_names}] in log file")
            gate_names = gate_names[np.logical_not(name_match)]

        mask = mask.loc[gate_names]
        mask.index = self.gates.index[np.where(name_match==False)[0]]

        return mask, is_oc_time