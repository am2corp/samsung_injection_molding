# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatNodeCoordinateType import FeatNodeCoordinateType

# %%

NX = 20
NY = 30
NZ = 3

class FeatProductGrid(tp.NamedTuple):
    
    grid_coordinates: Array[float,Shape['n_grid, xyz']]
    dxyz: Array[float,Shape['xyz']]
    product_idx: Array[int,Shape['n_product']]
    grid_idx: Array[int,Shape['n_product']]
    grid_density: Array[int,Shape['n_grid']]

    product_coordinates: Array[float,Shape['n_product, xyz']]

    @classmethod
    def from_product_coordinates(
        cls,
        product_coordinates: Array[float,Shape['n_product, xyz']]
    ) -> "FeatProductGrid":
        
        grid_coordinates, dxyz, xyz_min = cls._create_grid_coordinates(coordinates=product_coordinates)

        node_idx, grid_idx = cls._get_node2grid_sr(
            node_coordinates=product_coordinates,
            xyz_min=xyz_min,
            dxyz=dxyz,
            nx=NX, ny=NY, nz=NZ
        )

        # Grid features can be computed using those segment methods
        n_grids = len(grid_coordinates)
        grid_density = snp.segment_sum(data=np.ones_like(grid_idx),
                                        segment_ids=grid_idx,
                                        num_segments=n_grids)
        """
        grid_features = snp.segment_mean(data=node_features[node_idx],
                                        segment_ids=grid_idx,
                                        num_segments=n_grids)
        """

        return cls(
            product_idx=node_idx,
            grid_idx=grid_idx,
            grid_coordinates=grid_coordinates,
            dxyz=dxyz,
            grid_density=grid_density,
            product_coordinates=product_coordinates
        )
    
    @classmethod
    def from_featdata(
        cls, feat_data: FeatNodeCoordinateType
    ) -> "FeatProductGrid":

        product_coordinates = feat_data.node_coordinates[feat_data.node_type[:,[1,2]].sum(axis=1)>=1]
        
        return cls.from_product_coordinates(
            product_coordinates=product_coordinates
        )

    @classmethod
    def _create_grid_coordinates(
        cls,
        coordinates: Array[float,Shape['n_node, xyz']]
    ) -> tp.Tuple[Array[float,Shape['n_grid, xyz']],
                Array[float,Shape['xyz']],
                Array[float,Shape['xyz']]]:
        
        xyz_min, xyz_max = np.min(coordinates,axis=0), np.max(coordinates,axis=0)

        x_slice = complex(0,NX)
        y_slice = complex(0,NY)
        z_slice = complex(0,NZ)

        xi,yi,zi = np.mgrid[xyz_min[0]:xyz_max[0]:x_slice,
                            xyz_min[1]:xyz_max[1]:y_slice,
                            xyz_min[2]:xyz_max[2]:z_slice]

        grid_coordinates = np.vstack([item.ravel() for item in [xi, yi, zi]]).T

        dxyz = (xyz_max - xyz_min) / (np.array([NX,NY,NZ]) - 1)

        return grid_coordinates, dxyz, xyz_min
    
    @classmethod
    def _get_node2grid_sr(
        cls,
        node_coordinates: Array[float,Shape['n_node, xyz']],
        xyz_min: Array[float,Shape['xyz']],
        dxyz: Array[float,Shape['xyz']],
        nx: int, ny: int, nz: int
        ) -> tp.Tuple[Array[int, Shape['n_product']], Array[int, Shape['n_product']]]:
        """
        Assigns each node to a grid cell using direct, vectorized calculation.
        This approach is highly efficient in both speed and memory.
        """
        # Create a copy to avoid modifying the original array
        node_coords = node_coordinates.copy()

        # Handle the case where a dimension has no extent (e.g., a 2D plane)
        # to prevent division by zero.
        dxyz_safe = np.where(dxyz == 0, 1, dxyz)
        
        # For dimensions with no extent, center the nodes to ensure they fall within the grid
        zero_extent_dims = np.where(dxyz == 0)[0]
        if len(zero_extent_dims) > 0:
            node_coords[:, zero_extent_dims] = xyz_min[zero_extent_dims]

        # Calculate 3D grid indices for each node
        indices_3d = np.floor((node_coords - xyz_min) / dxyz_safe).astype(np.int32)

        # Clip indices to be within the valid grid range [0, N-1] for robustness
        indices_3d[:, 0] = np.clip(indices_3d[:, 0], 0, nx - 1)
        indices_3d[:, 1] = np.clip(indices_3d[:, 1], 0, ny - 1)
        indices_3d[:, 2] = np.clip(indices_3d[:, 2], 0, nz - 1)

        # Convert 3D indices to a flat 1D grid index.
        # The multiplication factors must match the raveling order of np.mgrid.
        grid_idx = (indices_3d[:, 0] * (ny * nz) +
                    indices_3d[:, 1] * nz +
                    indices_3d[:, 2])

        # Create an index array for each node
        node_idx = np.arange(len(node_coordinates))

        return node_idx, grid_idx
