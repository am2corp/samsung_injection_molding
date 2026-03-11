#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils.Element1DExtract import Element1DCold

from injection_simulation.src.pkg_module_tuple.RawData.General.RawDataProperties import RawDataPropertiesOnlyFloat

#%%
class RawDataForPhoneDeflection(tp.NamedTuple):

    coordinates: pd.DataFrame
    element_1d: pd.DataFrame # Cold Runner related data from UDM file
    edges: pd.DataFrame
    properties: pd.DataFrame
    pack_holding: pd.DataFrame

    # GT data
    deflection:pd.DataFrame = None

    @classmethod
    def from_files(
        cls,
        coordinates_csv: str,
        edges_csv:str,
        properties_csv:str,
        element_1d_udm:str,
        pack_holding_csv:str,

        deflection_csv: str = None
    ) -> 'RawDataForPhoneDeflection':

        coordinates = pd.read_csv(coordinates_csv,index_col=0)[['X','Y','Z']]
        coordinates = coordinates.sort_index()
        coordinates, has_permuted = cls._check_xy(coordinates_df=coordinates)

        # Edges correspond to the Product Mesh Element (Tetra)
        edges = pd.read_csv(edges_csv)
        edges = edges.set_index('ElementIndex')
        edges = edges[['Node1','Node2','Node3','Node4']]

        properties = RawDataPropertiesOnlyFloat.from_file(properties_csv=properties_csv).properties

        element_1d_process = Element1DCold()
        element_1d_process.load_1d_data_from_udm(path=element_1d_udm)
        element_1d_process.load_tset_form_udm(path=element_1d_udm)
        element_1d_process.load_coordinates_df(coordinates_df=coordinates)
        element_1d_process.merge_with_tset()
        element_1d_process.merge_with_coordinates()

        element_1d_df = element_1d_process.df

        pack_holding = pd.read_csv(pack_holding_csv)

        deflection = None
        if not deflection_csv is None :
            deflection = pd.read_csv(deflection_csv,index_col=0)
            deflection.index = deflection.index.str.replace('N','').astype(int)
            deflection = deflection.sort_index()

            if has_permuted:
                tmp = deflection['Y'].copy()
                deflection['Y'] = deflection['X']
                deflection['Y'] = tmp

        return cls(
            coordinates=coordinates,
            element_1d=element_1d_df,
            edges=edges,
            properties=properties,
            pack_holding=pack_holding,
            deflection=deflection
        )
        
    @classmethod
    def _check_xy(cls,
                    coordinates_df: pd.DataFrame,
    ) -> tp.Tuple[pd.DataFrame,bool]:

        """
            Phones have mostly short x-length and large y-length.
            Permute x <-> y if not and return permutation indicator boolean.
            Permutation indicator is used for Deflection permutation.
        """

        run_prod_coordinates_df = coordinates_df[coordinates_df['Z'] <0.05]

        xy_min = np.min(run_prod_coordinates_df[['X','Y']].values,axis=0)
        xy_max = np.max(run_prod_coordinates_df[['X','Y']].values,axis=0)

        xy_length = xy_max - xy_min

        has_permuted = False
        if xy_length[0] > xy_length[1]:
            has_permuted = True
            # print("Flipping")

            coordinates_permute_df = coordinates_df.copy()

            y_coord = coordinates_df['Y']
            x_coord = coordinates_df['X']

            coordinates_permute_df['X'] = y_coord
            coordinates_permute_df['Y'] = x_coord

            coordinates_permute_df['Y'] = -1 * coordinates_permute_df['Y'] # Camera holes are mostly at (x<0, y>0)

            coordinates_df = coordinates_permute_df

        return coordinates_df, has_permuted