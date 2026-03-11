# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class RawDataPhoneFacesProtocl(tp.Protocol):

    coordinates: DataFrame[float,Shape['n_nodes, xyz']]
    edges: DataFrame[int,Shape['n_element, tetrahedron_idx=4']]
    element_1d: DataFrame[float,Shape['n_runner_1d, n_features']]

#%%
class FeatPhoneFaces(tp.NamedTuple):

    product_coordinates: Array[float,Shape['n_product, xyz']]   
    product_node_type: Array[int,Shape['n_product, IsSurface/IsInternal/IsSurfaceHorizontal/IsSurfaceVertical=4']]
    product_raw_idx: Array[int,Shape['n_product']]
    product_is_linker: Array[int,Shape['n_product']]

    product_elements: Array[int,Shape['n_elements, tetra_idx']]

    product_faces: Array[int,Shape['n_faces, triangle_idx']] # intermediate results
    product_faces_type: Array[int,Shape['n_faces, IsSurface/IsInternal/IsSurfaceHorizontal/IsSurfaceVertical=4']]

    @classmethod
    def from_rawdata(
        cls,
        raw_data: RawDataPhoneFacesProtocl
    ) -> "FeatPhoneFaces":

        elements, product_raw_idx = cls._reset_element_idx(edges=raw_data.edges.values)
        product_coordinates = raw_data.coordinates.loc[product_raw_idx].values
        
        runner_raw_idx = np.unique(raw_data.element_1d[['Node1','Node2']])
        product_is_linker = cls._check_linker_nodes(product_raw_idx=product_raw_idx,
                                                    runner_raw_idx=runner_raw_idx)

        # Processing product element to get faces and distinguish surface/internal faces
        faces, _, faces_surface_idx = cls._create_faces_from_tetra(elements=elements)
        faces_is_surface = np.zeros(len(faces),dtype=int)
        faces_is_surface[faces_surface_idx] = 1
        faces_is_internal = 1 - faces_is_surface

        faces_type = np.stack([faces_is_surface, faces_is_internal]).T

        # Extract surface-faces, compute normals and determine horizontal/vertical surfaces
        faces_surface = faces[faces_surface_idx]
        surface_direction = cls._get_surface_type(faces_surface=faces_surface,
                                                    node_coordinates=product_coordinates)

        faces_surface_direction = np.zeros(shape=(len(faces_type),2))
        faces_surface_direction[faces_surface_idx] = surface_direction

        faces_type = np.concatenate([faces_type, faces_surface_direction],axis=-1)

        # Attribute node types based on faces type
        node_category = snp.segment_max(np.repeat(faces_type[:,[0,2,3]],repeats=3,axis=0),
                        segment_ids=faces.flatten(),
                        num_segments=faces.max() + 1)
        node_category = np.nan_to_num(node_category,neginf=0).astype(int)

        return cls(
            product_coordinates=product_coordinates,
            product_node_type=node_category, 
            product_raw_idx=product_raw_idx,
            product_is_linker=product_is_linker.astype(int),

            product_elements=elements,
            product_faces=faces,
            product_faces_type=faces_type,
        )
    
    @classmethod
    def _reset_element_idx(cls,
                            edges:Array[int,Shape['n_element, tetra']]
                            ) -> Array[int,Shape['n_element, tetra']]:
        
        product_raw_idx, elements = np.unique(edges,return_inverse=True)

        elements = elements.reshape(edges.shape)

        return elements, product_raw_idx
    
    @classmethod
    def _create_faces_from_tetra(cls,
                                elements:Array[int,Shape['n_elements, tetra']],
                                ) -> tp.Tuple[
                                    Array[int,Shape['n_faces, tri']],
                                    Array[int,Shape['n_unique_faces, tri']],
                                    Array[int,Shape['n_surfaces']]]:
        
        face_indices = np.array([
        [0, 1, 2],
        [0, 1, 3],
        [0, 2, 3],
        [1, 2, 3]
        ])
        all_faces = elements[:, face_indices].reshape(-1, 3)
        all_faces.sort(axis=1) # Inplace sort

        sorted_indices = np.lexsort((all_faces[:, 0], all_faces[:, 1],all_faces[:,2]))   
        all_faces_sorted = all_faces[sorted_indices]
        
        # Retrieve unique mask and count. Equivalent to np.unique(all_faces,axis=0, return_counts=True) But faster
        unique_mask = np.concatenate(([True], np.any(all_faces_sorted[1:] != all_faces_sorted[:-1], axis=1)))
        unique_starts_idx = np.where(unique_mask)[0]
        counts = np.diff(np.append(unique_starts_idx, len(all_faces)))
        unique_faces = all_faces_sorted[unique_starts_idx]
        
        # Retrieve faces occuring only once = surface faces
        faces_surface_idx = unique_starts_idx[np.where(counts==1)[0]]

        return all_faces_sorted, unique_faces, faces_surface_idx

    @classmethod
    def _get_surface_type(cls,
                        faces_surface: Array[int,Shape['n_faces, tri']],
                        node_coordinates: Array[float,Shape['n_nodes, xyz']],
                        ) -> Array[int,Shape['n_faces, IsSurfaceHorizontal/IsSufraceVertical=2']]:
    
        # Compute faces normals
        faces_coordinates = node_coordinates[faces_surface] # (n_faces, n_triangle, xyz)

        ab = faces_coordinates[:,1] - faces_coordinates[:,0]
        ac = faces_coordinates[:,2] - faces_coordinates[:,0]

        surface_normals = np.cross(ab,ac,axis=-1)
        surface_normals = surface_normals / np.linalg.norm(surface_normals,axis=-1,keepdims=True)

        is_horiz = (np.abs(surface_normals[:,2])<1e-1).astype(int) 
        is_verti = (np.abs(surface_normals[:,2])>(1-1e-1)).astype(int)
        surface_catergory = np.stack([is_horiz,is_verti]).T

        return surface_catergory

    @classmethod
    def _check_linker_nodes(cls,
                            product_raw_idx: Array[int,Shape['n_product']],
                            runner_raw_idx: Array[int,Shape['n_runner']]
                            ) -> Array[int,Shape['n_product']]:

        is_linker = np.isin(product_raw_idx,runner_raw_idx)

        return is_linker.astype(int) # Binary