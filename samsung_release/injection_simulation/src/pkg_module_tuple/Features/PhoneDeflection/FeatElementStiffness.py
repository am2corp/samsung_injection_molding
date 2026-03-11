# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp
import jax

# %%
class FeatElementStiffnessProtocol(tp.Protocol):

    product_coordinates: Array[float, Shape["n_product, xyz"]]
    product_elements: Array[int, Shape["n_elements, tetra_idx"]]


# %%
class FeatElementStiffness(tp.NamedTuple):

    product_elements: Array[
        int, Shape["n_elements, tetra_idx"]
    ]  # Same element indices but the order is such that the tetrahedron is right-handed

    product_element_stiffness: Array[float, Shape["n_elements, 12, 12"]]  # unit is N/mm
    product_element_volume: Array[float, Shape["n_elements"]]

    product_node_stiffness_statistics: Array[float,Shape['n_nodes, min/max/avg, 9']] 

    STIFFNESS_CLIP = 1.5 * 1e4 

    @classmethod
    def from_feat(
        cls, feat_data: FeatElementStiffnessProtocol
    ) -> "FeatElementStiffness":

        elements = feat_data.product_elements
        node_coordinates = feat_data.product_coordinates

        element_volume, product_elements = (
            cls._compute_volume_wtih_correct_elements_order(
                node_coordinates=node_coordinates,
                elements=elements,
            )
        )

        elements = product_elements

        element_strain_matrix = cls._compute_strain_displacement_matrix_tet4(
            node_coordinates=node_coordinates,
            elements=elements,
            element_volume=element_volume,
        )

        constit_matrix = (
            cls._get_constitutive_matrix()
        )  # So far constant matrix. Can be modified based on the material

        element_stiffness = element_stiffness = (
            (element_strain_matrix.swapaxes(1, 2) @ constit_matrix)
            @ element_strain_matrix
        ) * np.expand_dims(element_volume, axis=(1, 2))

        element_stiffness = np.clip(
            element_stiffness, a_min=-cls.STIFFNESS_CLIP, a_max=cls.STIFFNESS_CLIP
        )  # Clipping in case of High values

        product_node_stiffness_statistics = cls._extact_node_level_stiffness_statistics(
            element_stiffness=element_stiffness,
            elements=elements,
            n_nodes=len(node_coordinates)
        ) 

        return cls(
            product_elements=elements,
            product_element_stiffness=element_stiffness,
            product_element_volume=element_volume,
            product_node_stiffness_statistics=product_node_stiffness_statistics,
        )

    #----------
    @classmethod
    def _compute_volume_wtih_correct_elements_order(
        cls,
        node_coordinates: Array[float, Shape["n_nodex, xyz"]],
        elements: Array[int, Shape["n_element, 4"]],
        coordinates_scaler: float = 1e3,  # milimeter scale
    ) -> tp.Tuple[Array[float, Shape["n_element,"]], Array[int, Shape["n_element,"]]]:

        element_coordinates = node_coordinates[elements]
        n_element = len(elements)
        ones_col = np.ones((n_element, 4, 1))
        element_coordinates_mm = element_coordinates * coordinates_scaler

        J_temp = np.concatenate((ones_col, element_coordinates_mm), axis=2)
        element_volume = np.linalg.det(J_temp) / 6.0

        # Changing indices order so that the tetrahedron is right-handed
        indices_to_flip = np.where(element_volume < 0)[0]
        corrected_elements = elements.copy()
        if len(indices_to_flip) > 0:

            temp = corrected_elements[indices_to_flip, 1].copy()
            corrected_elements[indices_to_flip, 1] = corrected_elements[
                indices_to_flip, 2
            ]
            corrected_elements[indices_to_flip, 2] = temp

        element_volume[indices_to_flip] = -1 * element_volume[indices_to_flip]

        return element_volume, corrected_elements

    @classmethod
    def _compute_strain_displacement_matrix_tet4(
        cls,
        node_coordinates: Array[float, Shape["n_nodes, xyz"]],
        elements: Array[int, Shape["n_element, n_nodes=4"]],
        element_volume: Array[float, Shape["n_element, "]] = None,
        coordinates_scaler: float = 1e3,  # milimeter scale
    ) -> Array[float, Shape["n_elements, 6, 12"]]:
        """
        Computes the constant strain-displacement (B) matrix for a batch of 4-node
        tetrahedron elements using vectorized NumPy operations.

        """
        n_element = len(elements)
        element_coords = node_coordinates[elements] * coordinates_scaler

        # --- Step 1 & 2: Calculate J_temp and 6V (Volume) for the batch ---

        # J_temp: (n_element, 4, 4)
        # Concatenate a column of ones (n_element, 4, 1) with coordinates (n_element, 4, 3)
        ones_col = np.ones((n_element, 4, 1))
        J_temp = np.concatenate((ones_col, element_coords), axis=2)

        # 6V: (n_element,) array of 6 * Volume
        six_V = element_volume * 6.0

        if element_volume is None:
            six_V = np.linalg.det(J_temp)

        # Reshape 6V for broadcasting (n_element, 1, 1)
        six_V_bcast = six_V[:, np.newaxis, np.newaxis]

        # --- Step 3: Calculate Inverse and Coefficients G ---

        # J_temp_inv: (n_element, 4, 4)
        J_temp_inv = np.linalg.inv(J_temp)

        # G = 6V * J_temp_inv[:, 1:4]
        # G (n_element, 4, 3) contains the [b_i, c_i, d_i] coefficients for all nodes and elements
        G = six_V_bcast * J_temp_inv[:, :, 1:4]

        # --- Step 4: Construct the B Matrix Batch (6 x 12 blocks) ---

        # b_vec, c_vec, d_vec are (n_element, 4) arrays
        b_vec, c_vec, d_vec = G[:, :, 0], G[:, :, 1], G[:, :, 2]
        zeros_vec = np.zeros_like(b_vec)

        # We compute the 6 rows of the B matrix. Each row (n_element, 12) is formed by:
        # 1. Stacking the (n_element, 4) component vectors along axis=2 -> (n_element, 4, 3)
        # 2. Reshaping to flatten the last two axes -> (n_element, 12)

        # Row 1 (epsilon_x: [b, 0, 0] for each node)
        B_row1 = np.stack([b_vec, zeros_vec, zeros_vec], axis=2).reshape(n_element, 12)

        # Row 2 (epsilon_y: [0, c, 0])
        B_row2 = np.stack([zeros_vec, c_vec, zeros_vec], axis=2).reshape(n_element, 12)

        # Row 3 (epsilon_z: [0, 0, d])
        B_row3 = np.stack([zeros_vec, zeros_vec, d_vec], axis=2).reshape(n_element, 12)

        # Row 4 (gamma_xy: [c, b, 0])
        B_row4 = np.stack([c_vec, b_vec, zeros_vec], axis=2).reshape(n_element, 12)

        # Row 5 (gamma_yz: [0, d, c])
        B_row5 = np.stack([zeros_vec, d_vec, c_vec], axis=2).reshape(n_element, 12)

        # Row 6 (gamma_zx: [d, 0, b])
        B_row6 = np.stack([d_vec, zeros_vec, b_vec], axis=2).reshape(n_element, 12)

        # Final B matrix: (n_element, 6, 12)
        B_batch = np.stack([B_row1, B_row2, B_row3, B_row4, B_row5, B_row6], axis=1)

        # --- Step 5: Normalize by 6V ---
        B_batch_normalized = B_batch

        return B_batch_normalized

    @classmethod
    def _get_constitutive_matrix(
        cls,
        E: float = 2.45 * 1e9,  # Young's Modulus in Pa
        nu: float = 0.3,  # Poisson ratio = around 0.3
    ) -> Array[float, Shape["n_elements, 12, 12"]]:
        """

        E: Young's modulus
        nu: Poisson's ratio


        """

        E = E * 1e-6  # in N/m2 -> N/mm2

        # Constitutive matrix for isotropic 3D elasticity
        C = (
            E
            / ((1 + nu) * (1 - 2 * nu))
            * np.array(
                [
                    [1 - nu, nu, nu, 0, 0, 0],
                    [nu, 1 - nu, nu, 0, 0, 0],
                    [nu, nu, 1 - nu, 0, 0, 0],
                    [0, 0, 0, (1 - 2 * nu) / 2, 0, 0],
                    [0, 0, 0, 0, (1 - 2 * nu) / 2, 0],
                    [0, 0, 0, 0, 0, (1 - 2 * nu) / 2],
                ]
            )
        )

        return C
    
    @classmethod
    def _extact_node_level_stiffness_statistics(
        cls,
        element_stiffness: Array[float,Shape['n_elements, 12 ,12']],
        elements: Array[int,Shape['n_elements, tet4']],
        n_nodes: int,
    ) -> Array[float, Shape["n_nodes, min/max/avg, 9"]]:
        """

        For each node compute the min/max/avg stiffness from elemetns which the node is included.
        This step is done mainly to get features at node levels

        """

        elements_flatten = elements.flatten()

        receivers = np.repeat(elements_flatten,4)

        es_flatten = element_stiffness.reshape((-1,4,3,4,3)) # Decompose the 12 by 12 matrix by (4,3) * (4,3)
        es_flatten = es_flatten.swapaxes(2,3)
        es_flatten = es_flatten.reshape((-1,16,3,3))
        es_flatten = es_flatten.reshape((-1,3,3))
        es_flatten = es_flatten.reshape((-1,9))

        node_strain_max = snp.segment_max(data=es_flatten,
                        segment_ids=receivers,
                        num_segments=n_nodes) # (n_nodes, 9)

        node_strain_min = snp.segment_min(data=es_flatten,
                        segment_ids=receivers,
                        num_segments=n_nodes)

        node_strain_avg = snp.segment_sum(data=es_flatten,
                                        segment_ids=receivers,
                                        num_segments=n_nodes)

        return np.stack([node_strain_min,node_strain_max,node_strain_avg],axis=1)
    
    @classmethod
    def _extact_node_level_stiffness_statistics_jax(
        cls,
        element_stiffness: Array[float,Shape['n_elements, 12 ,12']],
        elements: Array[int,Shape['n_elements, tet4']],
        n_nodes: int,
    ) -> Array[float, Shape["n_nodes, min/max/avg, 9"]]:
        """

        For each node compute the min/max/avg stiffness from elemetns which the node is included.
        This step is done mainly to get features at node levels

        """

        elements_flatten = elements.flatten()

        receivers = np.repeat(elements_flatten,4)

        es_flatten = element_stiffness.reshape((-1,4,3,4,3)) # Decompose the 12 by 12 matrix by (4,3) * (4,3)
        es_flatten = es_flatten.swapaxes(2,3)
        es_flatten = es_flatten.reshape((-1,16,3,3))
        es_flatten = es_flatten.reshape((-1,3,3))
        es_flatten = es_flatten.reshape((-1,9))

        node_strain_max = jax.ops.segment_max(data=es_flatten,
                        segment_ids=receivers,
                        num_segments=n_nodes) # (n_nodes, 9)

        node_strain_min = jax.ops.segment_min(data=es_flatten,
                        segment_ids=receivers,
                        num_segments=n_nodes)

        node_strain_avg = jax.ops.segment_sum(data=es_flatten,
                                        segment_ids=receivers,
                                        num_segments=n_nodes)
        node_strain_deg = jax.ops.segment_sum(data=np.ones_like(es_flatten),
                                        segment_ids=receivers,
                                        num_segments=n_nodes)
        node_strain_avg = node_strain_avg / node_strain_deg

        return np.stack([node_strain_min,node_strain_max,node_strain_avg],axis=1)
