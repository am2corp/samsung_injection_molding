#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils.LogFile import FillingTable

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataGates import(
    RawDataGatesProtocol, 
    RawDataGatesUniqueBottom
    )

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataVGC import(
    RawDataVGCProtocol, 
    RawDataVGCTrigger
    )

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataProperties import (
    RawDataPropertiesProtocol, 
    RawDataPropertiesOnlyFloat
    )

#%%

class RawDataForClampForce(tp.NamedTuple):
    """
    A container for all raw data required for clamp force modeling.

    This class orchestrates the loading and preprocessing of various data sources
    (coordinates, gates, VGC, etc.) into a single, structured object.
    """
    coordinates: pd.DataFrame
    gates: pd.DataFrame
    vgc:pd.DataFrame

    edges: pd.DataFrame
    properties: pd.DataFrame

    pack_holding: pd.DataFrame

    # Raw Data for tarining. Default=None if inference inference
    clampforce: pd.DataFrame = None 

    # Raw Data for inference
    filltime:pd.DataFrame = None

    @classmethod
    def from_dfs(cls,
        coordinates: pd.DataFrame,
        gates: pd.DataFrame,
        vgc:pd.DataFrame,

        edges: pd.DataFrame,
        properties: pd.DataFrame,

        pack_holding: pd.DataFrame,

        runner: pd.DataFrame = None,
        # Raw Data for training. Default=None if inference inference
        clampforce: pd.DataFrame = None,
        # filling_table: pd.DataFrame = None,

        # Raw Data for inference
        filltime:pd.DataFrame = None,

        # All files are read with pd.read_csv(file_path) without any option
    ):

        coordinates = coordinates.set_index('NodeIndex')
        coordinates = coordinates[['X','Y','Z']]
        
        # Load and preprocess data using dedicated classes
        gates_data:RawDataGatesProtocol = RawDataGatesUniqueBottom.from_df(gates_df=gates)
        vgc_data:RawDataVGCProtocol = RawDataVGCTrigger.from_df(vgc_df=vgc)
        properties_data:RawDataPropertiesProtocol = RawDataPropertiesOnlyFloat.from_df(properties_df=properties)

        edges = edges.set_index('ElementIndex')
        edges = edges[['Node1','Node2','Node3']]

        if not runner is None:
            coordinates = cls._filter_runners_from_coordinates(coordinates_df=coordinates,
                                                runners_df=runner)

        if not clampforce is None:
            clampforce = clampforce[['Time','Value']]
            clampforce = clampforce.sort_values(by='Time')

        if not pack_holding is None:
            pack_holding = pack_holding[['Duration','Pressure']] # units are second/MPa
            for col in pack_holding:
                pack_holding.loc[:,col] = pack_holding[col].str.replace(r'[^0-9.]', '', regex=True).astype(float)

        if not filltime is None:

            if filltime.index.name != 'NodeIndex':
                filltime = filltime.set_index('NodeIndex')

            if filltime.index.dtype != int:
                filltime.index = filltime.index.str.replace('N','').astype(int)
                
            filltime = filltime.sort_index()

        return cls(
            coordinates=coordinates,
            gates=gates_data.gates,
            vgc=vgc_data.vgc,
            edges=edges,
            properties=properties_data.properties,
            pack_holding=pack_holding,
            clampforce=clampforce,
            filltime=filltime
        )

    @classmethod
    def from_files(
        cls,
        coordinates_csv: str,
        gates_csv: str,
        vgc_csv:str,
        edges_csv:str,
        properties_csv:str,

        pack_holding_csv:str=None,
        runners_csv:str = None,
        clampforce_csv: str = None,
        filltime_csv: str = None
    ) -> 'RawDataForClampForce':

        coordinates = pd.read_csv(coordinates_csv)
        gates = pd.read_csv(gates_csv)
        vgc = pd.read_csv(vgc_csv)
        properties = pd.read_csv(properties_csv)
        edges = pd.read_csv(edges_csv)
        pack_holding = pd.read_csv(pack_holding_csv) if pack_holding_csv is not None else None
        runner = pd.read_csv(runners_csv) if runners_csv is not None else None
        clampforce = pd.read_csv(clampforce_csv) if clampforce_csv is not None else None
        filltime = pd.read_csv(filltime_csv) if filltime_csv is not None else None

        return cls.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            edges=edges,
            pack_holding=pack_holding,
            runner=runner,
            clampforce=clampforce,
            filltime=filltime
        )
    
    @classmethod
    def _filter_runners_from_coordinates(cls,
                                        coordinates_df: pd.DataFrame,
                                        runners_df: pd.DataFrame
                                        ) -> DataFrame[float,Shape['n_node, xyz']]:
        """
        Removes runner nodes from the main coordinate DataFrame.

        Args:
            coordinates_df: DataFrame with all node coordinates.
            runners_df: DataFrame containing the indices of runner nodes.

        Returns:
            A filtered DataFrame containing only non-runner nodes.
        """
        
        _ridx = runners_df.index
        index = np.setdiff1d(coordinates_df.index, _ridx)

        return coordinates_df.loc[index]
# %%