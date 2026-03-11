# %%
import typing as tp

import numpy as np
import pandas as pd

from scipy.spatial import KDTree

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame
from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp
from injection_simulation.src.pkg_module_tuple.Features.PhoneDeflection.FeatPhoneFaces import FeatPhoneFaces

#%%
class FeatZMax(tp.NamedTuple):

    """
        Surface-centered z-axis distance. Defining thickness is easy for phone data thus, using z-max as pseudo thickness
    """

    node_zmax: Array[float,Shape['n_nodes']]
    surface_zmax: Array[float,Shape['n_surface']]

    @classmethod
    def from_featdata(
        cls,
        feat_data: FeatPhoneFaces
    ) -> "FeatZMax":

        coordinates = feat_data.product_coordinates
        faces = feat_data.product_faces
        faces_type = feat_data.product_faces_type

        is_surface = ((faces_type[:,0]==1)).astype(int)
        surfaces_faces = faces[is_surface==1]

        faces_coord = coordinates[surfaces_faces]
        faces_coord_avg = np.mean(faces_coord,axis=1)

        kdt = KDTree(data=faces_coord_avg[:,:2])
        _,close_id = kdt.query(faces_coord_avg[:,:2],k=2)

        z_max = np.abs(faces_coord_avg[:,2] - faces_coord_avg[close_id[:,1],2])

        z_max_nodes = snp.segment_max(z_max,
                        segment_ids=surfaces_faces.flatten(),
                        num_segments=len(coordinates))

        return cls(
            node_zmax=z_max_nodes,
            surface_zmax=z_max,
        )
    