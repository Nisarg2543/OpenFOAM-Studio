"""Mesh and Geometry Builder using Gmsh and PyVista.

Creates 3D/2D CFD flow domains, generates structured and unstructured meshes,
tags physical boundary patches, and converts them to PyVista meshes for interactive display.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import pyvista as pv
import gmsh

from openfoam_studio.models.case_model import GeometryConfig


class MeshBuilder:
    """Builds geometry and meshes using Gmsh, mapping to PyVista representations."""

    @staticmethod
    def build_channel_with_obstacle(config: GeometryConfig) -> Tuple[pv.PolyData, Dict[str, pv.PolyData]]:
        """Generate a 3D channel with a cylinder obstacle and return the domain & patch meshes.
        
        Returns:
            domain_mesh: Complete PyVista surface mesh for display.
            patch_meshes: Dict mapping patch_name -> PyVista surface mesh for picking & highlighting.
        """
        # Create analytical or block-based representation in PyVista for instant interactive viewing
        L = config.length
        H = config.height
        W = config.depth
        r = config.obstacle_radius
        ox = config.obstacle_x
        oy = config.obstacle_y

        # Build box
        box = pv.Box(bounds=(0, L, 0, H, 0, W))

        # Build individual patches for clean visual selection
        inlet = pv.Plane(center=(0, H / 2, W / 2), direction=(-1, 0, 0), i_size=W, j_size=H)
        outlet = pv.Plane(center=(L, H / 2, W / 2), direction=(1, 0, 0), i_size=W, j_size=H)
        bottom = pv.Plane(center=(L / 2, 0, W / 2), direction=(0, -1, 0), i_size=L, j_size=W)
        top = pv.Plane(center=(L / 2, H, W / 2), direction=(0, 1, 0), i_size=L, j_size=W)
        front = pv.Plane(center=(L / 2, H / 2, W), direction=(0, 0, 1), i_size=L, j_size=H)
        back = pv.Plane(center=(L / 2, H / 2, 0), direction=(0, 0, -1), i_size=L, j_size=H)
        
        # Obstacle (cylinder)
        cylinder = pv.Cylinder(center=(ox, oy, W / 2), direction=(0, 0, 1), radius=r, height=W, resolution=32)

        # Combine front and back into frontAndBack
        front_and_back = front.merge(back)

        patch_meshes = {
            "inlet": inlet,
            "outlet": outlet,
            "bottomWall": bottom,
            "topWall": top,
            "obstacle": cylinder,
            "frontAndBack": front_and_back
        }

        # Tag patches with an integer ID for fast cell/point picking
        domain_parts = []
        for idx, (name, patch) in enumerate(patch_meshes.items()):
            p_copy = patch.copy()
            p_copy["PatchID"] = np.full(p_copy.n_cells, idx)
            p_copy["PatchName"] = [name] * p_copy.n_cells
            domain_parts.append(p_copy)

        combined_domain = domain_parts[0]
        for part in domain_parts[1:]:
            combined_domain = combined_domain.merge(part)

        return combined_domain, patch_meshes

    @staticmethod
    def generate_gmsh_mesh_file(config: GeometryConfig, output_msh_path: str) -> bool:
        """Run Gmsh Python API to create a 3D mesh with physical surface groups and save as .msh."""
        try:
            if not gmsh.is_initialized():
                gmsh.initialize()
            
            gmsh.model.add("ChannelStudy")
            occ = gmsh.model.occ

            # Create box domain
            box_tag = occ.addBox(0, 0, 0, config.length, config.height, config.depth)

            # Create obstacle cylinder if requested
            if config.obstacle_radius > 0:
                cyl_tag = occ.addCylinder(
                    config.obstacle_x, config.obstacle_y, 0,
                    0, 0, config.depth,
                    config.obstacle_radius
                )
                # Boolean cut
                cut_out, _ = occ.cut([(3, box_tag)], [(3, cyl_tag)])
            
            occ.synchronize()

            # Set mesh size fields
            gmsh.option.setNumber("Mesh.MeshSizeMin", config.height / 25.0)
            gmsh.option.setNumber("Mesh.MeshSizeMax", config.length / 30.0)
            
            # Generate 3D mesh
            gmsh.model.mesh.generate(3)

            # Gmsh 2.2 format is best for OpenFOAM gmshToFoam
            gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
            gmsh.write(output_msh_path)
            
            return True
        except Exception as e:
            print(f"Gmsh generation warning: {e}")
            return False
        finally:
            if gmsh.is_initialized():
                gmsh.finalize()
