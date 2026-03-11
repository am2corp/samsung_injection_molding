#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class FeatElementCoordinatesProtocol(tp.Protocol):
    element_coordinates: Array[float, Shape['n_element, 3, xyz']]

#%%
class FeatElementGeometry(tp.NamedTuple):

    element_area: Array[float, Shape['n_element']]
    element_normal: Array[float, Shape['n_element, xyz']]

    @classmethod
    def from_featdata(cls, feat_data: FeatElementCoordinatesProtocol) -> "FeatElementGeometry":
        
        # Filter nodes and get element positions
        element_coordinates = feat_data.element_coordinates

        # Compute geometric properties
        element_area, element_normal = cls._compute_area_and_normal(element_coordinates)

        return cls(
            element_area=element_area,
            element_normal=element_normal,
        )
    
    @staticmethod
    def _compute_area_and_normal(
        element_position: Array[float, Shape['n_element, 3, xyz']]
    ) -> tuple[Array[float, Shape['n_element, 1']], Array[float, Shape['n_element, xyz']]]:
        """Computes the area and normal vector for each triangular element."""
        
        # v1 and v2 are vectors representing two edges of the triangle
        v1 = element_position[:, 1, :] - element_position[:, 0, :]
        v2 = element_position[:, 2, :] - element_position[:, 0, :]
        
        # The cross product is a vector perpendicular to the triangle's plane
        cross_product = np.cross(v1, v2)
        norm_cross_product = np.linalg.norm(cross_product, axis=1, keepdims=True)

        # The area is half the magnitude (norm) of the cross product vector
        element_area = 0.5 * norm_cross_product
        
        # The normal vector is the normalized cross product
        element_normal = cross_product / np.where(norm_cross_product == 0, 1e-8, norm_cross_product)
        
        return element_area, element_normal