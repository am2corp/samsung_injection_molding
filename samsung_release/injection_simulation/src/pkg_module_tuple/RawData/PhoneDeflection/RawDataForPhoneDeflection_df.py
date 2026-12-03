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

    # [PATCH fix_y_direction_deflection] (X, Y) rotation applied by the preprocessing: [x, y]_processed = T @ [x, y]_original
    xy_transform: np.ndarray = None

    @classmethod
    def _processing(
        cls,
        coordinates: pd.DataFrame,
        edges: pd.DataFrame,
        properties: pd.DataFrame,
        pack_holding:pd.DataFrame,
        runner_element: pd.DataFrame=None,
        tcode_runner:pd.DataFrame=None,
        element_1d_udm:str = None,
        deflection: pd.DataFrame= None,  
    ) -> "RawDataForPhoneDeflection":
        
        coordinates = coordinates.set_index('NodeIndex')
        coordinates = coordinates[['X','Y','Z']]
        coordinates = coordinates.sort_index()
        coordinates, has_permuted = cls._check_xy(coordinates_df=coordinates)

        edges = edges.set_index("ElementIndex")
        edges = edges[["Node1", "Node2", "Node3", "Node4"]]

        properties = RawDataPropertiesOnlyFloat.from_df(properties_df=properties).properties

        element_1d_processor = Element1DCold()
        if element_1d_udm is None:
            element_1d_processor.load_1d_data_from_df(df=runner_element)
            element_1d_processor.load_tset_from_df(tset_df=tcode_runner)

        else:
            element_1d_processor.load_1d_data_from_udm(path=element_1d_udm)
            element_1d_processor.load_tset_form_udm(path=element_1d_udm)

        element_1d_processor.merge_with_tset()

        coordinates = cls._center_to_start_node(
            element_1d_df=element_1d_processor.df,
            coordinates_df=coordinates,
            edges_df=edges,
        )
        # [PATCH fix_y_direction_deflection] 180-degree consistency: product on the +Y side of the start node.
        coordinates, has_flipped = cls._fix_y_direction(coordinates_df=coordinates, edges_df=edges)
        element_1d_processor.merge_with_coordinates(coord_df=coordinates)
        element_1d_df = element_1d_processor.df

        if not deflection is None :
            deflection = deflection.set_index('NodeIndex')
            deflection.index = deflection.index.str.replace('N','').astype(int)
            deflection = deflection.sort_index()

            if has_permuted:
                deflection_flip = deflection.copy()

                tmp = deflection_flip['Y'].copy()
                deflection_flip['Y'] = deflection_flip['X']
                deflection_flip['X'] = tmp
                deflection_flip['Y'] = -1 * deflection_flip['Y']

                deflection = deflection_flip

            # [PATCH fix_y_direction_deflection] rotate the deflection target like the coordinates
            if has_flipped:
                deflection = deflection.copy()
                deflection[['X','Y']] = -deflection[['X','Y']]


        return cls(
            coordinates=coordinates,
            element_1d=element_1d_df,
            edges=edges,
            properties=properties,
            pack_holding=pack_holding,
            deflection=deflection,
            # [PATCH fix_y_direction_deflection]
            xy_transform=cls._get_xy_transform(has_permuted=has_permuted, has_flipped=has_flipped),
        )

    @classmethod
    def from_files(
        cls,
        coordinates_csv: str,
        edges_csv: str,
        properties_csv: str,
        element_1d_udm: str,
        pack_holding_csv: str,
        deflectoin_csv: str = None,
    ) -> "RawDataForPhoneDeflection":

        coordinates = pd.read_csv(coordinates_csv)
        edges = pd.read_csv(edges_csv)
        properties = pd.read_csv(properties_csv)
        pack_holding = pd.read_csv(pack_holding_csv)
        deflection = None if deflectoin_csv is None else pd.read_csv(deflectoin_csv)

        return cls._processing(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            element_1d_udm=element_1d_udm,
            deflection=deflection,  # [PATCH fix_y_direction_deflection] was: filltime=deflection (no such argument)
            pack_holding=pack_holding,
        )
    
    @classmethod
    def from_dfs(
        cls,
        coordinates: str,
        edges: str,
        properties: str,
        runner_element: pd.DataFrame,
        pack_holding:pd.DataFrame,
        tcode_runner:pd.DataFrame,
        deflection: pd.DataFrame = None,
    ) -> "RawDataForPhoneDeflection":

        return cls._processing(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            runner_element=runner_element,
            tcode_runner=tcode_runner,
            pack_holding=pack_holding,
            deflection=deflection,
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
    
    # [PATCH fix_y_direction_deflection]
    @classmethod
    def _fix_y_direction(
        cls,
        coordinates_df: pd.DataFrame,
        edges_df: pd.DataFrame,
        ambiguity_ratio: float = 0.1,
    ) -> tp.Tuple[pd.DataFrame, bool]:
        """
        Resolve the 180-degree ambiguity left by _check_xy (which only puts the length along Y).
        Must run after _center_to_start_node (start node at X=0, Y=0).

        Convention: the product lies on the +Y side of the start node.
        If the product centroid is clearly on the -Y side, rotate 180 degrees around Z: (x, y) -> (-x, -y).
        If |mean Y| <= ambiguity_ratio * (Y extent), the direction cannot be decided reliably:
        coordinates are kept unchanged and a warning is raised.

        Returns the coordinates and a flip indicator, used to rotate the deflection the same way.
        """
        import warnings

        product_idx = np.unique(edges_df.values)
        product_y = coordinates_df.loc[coordinates_df.index.intersection(product_idx), "Y"].values

        mean_y = product_y.mean()
        extent_y = product_y.max() - product_y.min()

        if abs(mean_y) <= ambiguity_ratio * extent_y:
            warnings.warn(
                "Product lies on both sides of the start node along Y "
                f"(mean Y={mean_y:.4g}, Y extent={extent_y:.4g}): Y direction kept unchanged. "
                "Predictions for this part may depend on its orientation."
            )
            return coordinates_df, False

        has_flipped = False
        if mean_y < 0:
            has_flipped = True
            coordinates_df = coordinates_df.copy()
            coordinates_df[["X", "Y"]] = -coordinates_df[["X", "Y"]]

        return coordinates_df, has_flipped

    # [PATCH fix_y_direction_deflection]
    @classmethod
    def _get_xy_transform(cls, has_permuted: bool, has_flipped: bool) -> np.ndarray:
        """
        2x2 matrix T of the (X, Y) changes made by _check_xy and _fix_y_direction:
            [x, y]_processed = T @ [x, y]_original
        T is a rotation (orthogonal), so the inverse is T.T: used to bring predicted deflections
        back to the original axes.
        """
        T = np.eye(2)
        if has_permuted:
            T = np.array([[0., 1.], [-1., 0.]]) @ T   # (x, y) -> (y, -x)
        if has_flipped:
            T = -np.eye(2) @ T                        # (x, y) -> (-x, -y)
        return T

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