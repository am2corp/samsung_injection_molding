# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class RawDataRunnerGeometry(tp.Protocol):
    element_1d: pd.DataFrame

# %%
class FeatRunnerGeometry(tp.NamedTuple):

    element_1d_geometry: pd.DataFrame 

    @classmethod
    def from_rawdata(
        cls,
        raw_data: RawDataRunnerGeometry
    ) -> "FeatRunnerGeometry":
        
        element_1d: pd.DataFrame = raw_data.element_1d

        element_1d_geometry = cls._compute_added_features(element_1d=element_1d)

        return cls(
            element_1d_geometry = element_1d_geometry
        )

    @classmethod
    def _compute_added_features(cls,
                                element_1d: pd.DataFrame) -> pd.DataFrame:
        
        element_1d_geometry = element_1d.copy()

        # Compute the edge legnth
        element_1d_geometry['Length'] = cls._get_edge_length(pos1=element_1d_geometry[["X_Node1","Y_Node1","Z_Node1"]].values,
                                                        pos2=element_1d_geometry[["X_Node2","Y_Node2","Z_Node2"]].values)

        perim_surface_start_carry = list()
        perim_surface_end_carry = list()

        if element_1d_geometry.columns.str.startswith('Circle').any():
        # Convert Circle angle -> Circla diameter for tapered form
            end_diam = cls._get_circle_end_diameter_from_angle(D_in=element_1d_geometry['CircleStartDiam'],
                                            L=element_1d_geometry['Length'],
                                            angle_rad=element_1d_geometry['Angle'])
            element_1d_geometry['CircleEndDiam'] = np.where(np.isnan(element_1d_geometry['CircleEndDiam']),end_diam,element_1d_geometry['CircleEndDiam'])

            perim_surface_start_circle = cls._get_circle_perimeter_surface(diameter=element_1d_geometry['CircleStartDiam'])
            perim_surface_end_circle = cls._get_circle_perimeter_surface(diameter=element_1d_geometry['CircleEndDiam'])

            perim_surface_start_carry.append(perim_surface_start_circle) 
            perim_surface_end_carry.append(perim_surface_end_circle) 

        if element_1d_geometry.columns.str.startswith('Trap').any():
            perim_surface_start_trap = cls._get_trapeze_perimeter_surface(width1=element_1d_geometry['TrapStartTopWidth'],
                                                                    width2=element_1d_geometry['TrapStartBotWidth'],
                                                                    height=element_1d_geometry['TrapStartHeight']) 
            perim_surface_end_trap = cls._get_trapeze_perimeter_surface(width1=element_1d_geometry['TrapEndTopWidth'],
                                        width2=element_1d_geometry['TrapEndBotWidth'],
                                        height=element_1d_geometry['TrapEndHeight'])

            perim_surface_start_carry.append(perim_surface_start_trap) 
            perim_surface_end_carry.append(perim_surface_end_trap) 


        if element_1d_geometry.columns.str.startswith('Rect').any():
            perim_surface_start_rect = cls._get_rectangle_perimeter_surface(width=element_1d_geometry['RectStartWidth'],
                                                            height=element_1d_geometry['RectStartHeight'])
            perim_surface_end_rect = cls._get_rectangle_perimeter_surface(width=element_1d_geometry['RectEndWidth'],
                                                                height=element_1d_geometry['RectEndHeight'])
            
            perim_surface_start_carry.append(perim_surface_start_rect) 
            perim_surface_end_carry.append(perim_surface_end_rect) 


        perim_surface_start = np.nansum(perim_surface_start_carry,axis=0)
        perim_surface_end = np.nansum(perim_surface_end_carry,axis=0)
        element_1d_geometry[['StartPerimeter','StartSurface']] = perim_surface_start
        element_1d_geometry[['EndPerimeter','EndSurface']] = perim_surface_end

        # Hydraulic data
        element_1d_geometry['StartHydroDiameter'] = cls._get_hydraulic_diamter(surface=element_1d_geometry['StartSurface'],
                                                perimeter=element_1d_geometry['StartPerimeter'])

        element_1d_geometry['EndHydroDiameter'] = cls._get_hydraulic_diamter(surface=element_1d_geometry['EndSurface'],
                                                        perimeter=element_1d_geometry['EndPerimeter'])
        
        return element_1d_geometry

    @classmethod
    def _get_edge_length(cls,
                        pos1: Array[float,Shape['n_edge, xyz']],
                        pos2: Array[float,Shape['n_edge, xyz']]) -> Array[float,Shape['n_edge']]:

        return np.linalg.norm(pos1-pos2,axis=-1)

    @classmethod
    def _get_circle_end_diameter_from_angle(cls,
                                    D_in:Array[float,Shape['n_edge']],
                                    L:Array[float,Shape['n_edge']],
                                    angle_rad: Array[float,Shape['n_edge']])-> Array[float,Shape['n_edge']]:

        D_out = D_in + 2 * L * np.tan(angle_rad)
        return D_out

    @classmethod
    def _get_circle_perimeter_surface(cls,
                                    diameter: Array[float,Shape['n_edge']]) -> Array[float,Shape['n_edge, 2']]:

        r = diameter / 2

        return np.stack([2*np.pi*r,np.pi*r**2],axis=-1)
    
    @classmethod
    def _get_trapeze_perimeter_surface(cls,
        width1:Array[float,Shape['n_edge']],
        width2:Array[float,Shape['n_edge']],
        height:Array[float,Shape['n_edge']]
) -> Array[float,Shape['n_edge,2']]:
    
        surface = (width1+width2)*height * 0.5

        slant = np.sqrt(height**2 + ((width1 - width2)*0.5)**2)
        perimeter = width1 + width2 + 2*slant
        
        return np.stack([perimeter,surface],axis=-1)
    
    @classmethod
    def _get_rectangle_perimeter_surface(cls,
        width:Array[float,Shape['n_edge']],
        height:Array[float,Shape['n_edge']],
    ) -> Array[float,Shape['n_edge,2']]:
        
        surface = width * height 
        perimeter = width*2 + height*2

        return np.stack([perimeter,surface],axis=-1)
    
    @classmethod
    def _get_hydraulic_diamter(cls,
                        surface:Array[float,Shape['n_edge']],
                        perimeter:Array[float,Shape['n_edge']]
                        ) -> Array[float,Shape['n_edge']]:
    
        return 4*surface / perimeter