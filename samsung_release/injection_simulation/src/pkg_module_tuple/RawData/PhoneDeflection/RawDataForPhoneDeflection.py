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
        element_1d_process.merge_with_tset()

        coordinates = cls._center_to_start_node(element_1d_df=element_1d_process.df,
                                                coordinates_df=coordinates,
                                                edges_df=edges)
        
        element_1d_process.merge_with_coordinates(coord_df=coordinates)

        element_1d_df = element_1d_process.df

        pack_holding = pd.read_csv(pack_holding_csv)

        deflection = None
        if not deflection_csv is None :
            deflection = pd.read_csv(deflection_csv,index_col=0)
            deflection.index = deflection.index.str.replace('N','').astype(int)
            deflection = deflection.sort_index()

            if has_permuted:
                deflection_flip = deflection.copy()

                tmp = deflection_flip['Y'].copy()
                deflection_flip['Y'] = deflection_flip['X']
                deflection_flip['X'] = tmp
                deflection_flip['Y'] = -1 * deflection_flip['Y']

                deflection = deflection_flip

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

            coordinates_permute_df['Y'] = -1 * coordinates_permute_df['Y']

            coordinates_df = coordinates_permute_df

        return coordinates_df, has_permuted
    
    @classmethod
    def _center_to_start_node(
        cls,
        element_1d_df: pd.DataFrame,
        coordinates_df: pd.DataFrame,
        edges_df: pd.DataFrame,
    ) -> pd.DataFrame:

        runner_idx = np.unique(element_1d_df[["Node1", "Node2"]])
        runner_coord = coordinates_df.loc[runner_idx, ["X", "Y", "Z"]].values

        centered_start_node = np.logical_and(
            runner_coord[:, 0] == 0, runner_coord[:, 1] == 0
        )

        if not centered_start_node.any():
            # print("Centering start node")
            product_idx = np.unique(edges_df.values)
            hot_runner_idx = np.setdiff1d(coordinates_df.index, product_idx)
            hot_runner_idx = np.setdiff1d(hot_runner_idx, runner_idx)
            hot_runner_coord = coordinates_df.loc[hot_runner_idx][
                ["X", "Y", "Z"]
            ].values
            last_hot_runner_idx = np.argmin(hot_runner_coord[:,2]) # Lowest hot runner
            last_hot_runner_coord = hot_runner_coord[last_hot_runner_idx]
            center_node_idx = np.argmin(
                np.linalg.norm(runner_coord - last_hot_runner_coord, axis=-1)
            )
            shift_xy = runner_coord[center_node_idx][:2]  # No shift on z-axis
            coordinates_df[["X", "Y"]] = coordinates_df[["X", "Y"]] - shift_xy

        return coordinates_df