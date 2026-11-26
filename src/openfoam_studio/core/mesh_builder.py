"""Mesh and Geometry Builder using Gmsh and PyVista.

Creates 3D/2D CFD flow domains, generates structured and unstructured meshes,
tags physical boundary patches, and converts them to PyVista meshes for interactive display.
"""

from typing import Dict, Tuple, Optional
import numpy as np
import pyvista as pv
import gmsh

from openfoam_studio.models.case_model import GeometryConfig
from openfoam_studio.core.cad_composer import CADSceneComposer, CSGPrimitive


class MeshBuilder:
    """Builds geometry and meshes using Gmsh, mapping to PyVista representations."""

    @staticmethod
    def _build_naca0012_mesh(ox: float, oy: float, chord: float, aoa_deg: float, depth: float) -> pv.PolyData:
        """Construct a 3D NACA 0012 airfoil wing surface extruded across the span."""
        c = max(chord, 0.05)
        t = 0.12
        beta = np.linspace(0.0, np.pi, 45)
        xc = 0.5 * (1.0 - np.cos(beta))
        yt = 5.0 * t * (0.2969 * np.sqrt(xc) - 0.1260 * xc - 0.3516 * (xc**2) + 0.2843 * (xc**3) - 0.1015 * (xc**4))

        x_prof = np.concatenate([xc[::-1], xc[1:]]) * c - 0.25 * c
        y_prof = np.concatenate([yt[::-1], -yt[1:]]) * c

        # Rotate by angle of attack (nose up = negative rotation around quarter-chord)
        rad = -np.radians(aoa_deg)
        xr = x_prof * np.cos(rad) - y_prof * np.sin(rad) + ox
        yr = x_prof * np.sin(rad) + y_prof * np.cos(rad) + oy

        n = len(xr)
        pts_front = np.column_stack([xr, yr, np.zeros(n)])
        pts_back = np.column_stack([xr, yr, np.full(n, depth)])
        pts = np.vstack([pts_front, pts_back])

        faces = []
        for i in range(n - 1):
            faces.extend([4, i, i + 1, n + i + 1, n + i])
        return pv.PolyData(pts, faces).triangulate()

    @staticmethod
    def _build_ahmed_body_mesh(ox: float, H: float, slant_deg: float, depth: float) -> pv.PolyData:
        """Construct a 3D automotive Ahmed bluff body with a slanted fastback rear."""
        body_len = 0.55
        body_h = min(0.16, H * 0.4)
        clearance = min(0.03, H * 0.08)
        slant_len = 0.14
        slant_drop = slant_len * np.tan(np.radians(np.clip(slant_deg, 5.0, 40.0)))
        slant_drop = min(slant_drop, body_h * 0.7)

        x0 = ox - 0.15
        x1 = x0 + body_len - slant_len
        x2 = x0 + body_len
        y0 = clearance
        y1 = clearance + body_h
        y_rear = y1 - slant_drop

        prof_x = np.array([x0, x2, x2, x1, x0, x0])
        prof_y = np.array([y0, y0, y_rear, y1, y1, y0])
        n = len(prof_x)
        z0 = depth * 0.15
        z1 = depth * 0.85
        pts = np.vstack([
            np.column_stack([prof_x, prof_y, np.full(n, z0)]),
            np.column_stack([prof_x, prof_y, np.full(n, z1)]),
        ])
        faces = []
        for i in range(n - 1):
            faces.extend([4, i, i + 1, n + i + 1, n + i])
        return pv.PolyData(pts, faces).triangulate()

    @staticmethod
    def _build_heatsink_mesh(L: float, H: float, depth: float, num_fins: int) -> pv.PolyData:
        """Construct a multi-fin electronics heat sink array on the channel floor."""
        n_fins = max(2, min(num_fins, 10))
        x_start = L * 0.25
        x_end = L * 0.65
        fin_h = H * 0.45
        fin_w = (x_end - x_start) / (2.2 * n_fins)
        base = pv.Box(bounds=(x_start, x_end, 0.0, H * 0.06, 0.0, depth)).extract_surface(algorithm="dataset_surface").triangulate()
        combined = base
        xs = np.linspace(x_start + fin_w, x_end - fin_w, n_fins)
        for xf in xs:
            fin = pv.Box(bounds=(xf - fin_w * 0.5, xf + fin_w * 0.5, H * 0.06, fin_h, 0.0, depth)).extract_surface(algorithm="dataset_surface").triangulate()
            combined = combined.merge(fin)
        return combined

    @staticmethod
    def _build_mrf_impeller_mesh(L: float, H: float, depth: float) -> pv.PolyData:
        """Construct a 3D 4-blade rotating impeller hub and blades for MRF mixing."""
        cx, cy = 0.5 * L, 0.5 * H
        r_blade = min(L, H) * 0.24
        thick = min(L, H) * 0.035
        hub = pv.Cylinder(center=(cx, cy, depth * 0.5), direction=(0, 0, 1), radius=r_blade * 0.3, height=depth, resolution=24).triangulate()
        b_horiz = pv.Box(bounds=(cx - r_blade, cx + r_blade, cy - thick, cy + thick, 0.0, depth)).extract_surface(algorithm="dataset_surface").triangulate()
        b_vert = pv.Box(bounds=(cx - thick, cx + thick, cy - r_blade, cy + r_blade, 0.0, depth)).extract_surface(algorithm="dataset_surface").triangulate()
        return hub.merge(b_horiz).merge(b_vert)

    @staticmethod
    def _build_cyclone_vortex_finder(L: float, H: float, depth: float) -> pv.PolyData:
        """Construct a 3D internal vortex-finder core and conical separator baffle."""
        vortex_tube = pv.Cylinder(
            center=(0.32 * L, 0.5 * H, depth * 0.5),
            direction=(1, 0, 0),
            radius=0.18 * H,
            height=0.45 * L,
            resolution=28,
        ).triangulate()
        return vortex_tube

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

        # Build individual patches for clean visual selection
        left_or_inlet = pv.Plane(center=(0, H / 2, W / 2), direction=(-1, 0, 0), i_size=W, j_size=H)
        right_or_outlet = pv.Plane(center=(L, H / 2, W / 2), direction=(1, 0, 0), i_size=W, j_size=H)
        bottom = pv.Plane(center=(L / 2, 0, W / 2), direction=(0, -1, 0), i_size=L, j_size=W)
        top = pv.Plane(center=(L / 2, H, W / 2), direction=(0, 1, 0), i_size=L, j_size=W)
        front = pv.Plane(center=(L / 2, H / 2, W), direction=(0, 0, 1), i_size=L, j_size=H)
        back = pv.Plane(center=(L / 2, H / 2, 0), direction=(0, 0, -1), i_size=L, j_size=H)
        front_and_back = front.merge(back)

        if config.domain_type in ("square_cavity", "buoyant_cavity", "dam_break_cavity", "radiative_furnace_enclosure"):
            patch_meshes = {
                "leftWall": left_or_inlet,
                "rightWall": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "backward_facing_step":
            sh = min(config.step_height, H * 0.8)
            sx = min(config.step_x, L * 0.8)
            inlet_upper = pv.Plane(
                center=(0, sh + (H - sh) / 2, W / 2),
                direction=(-1, 0, 0),
                i_size=W,
                j_size=(H - sh),
            )
            step_wall = pv.Plane(
                center=(sx, sh / 2, W / 2),
                direction=(1, 0, 0),
                i_size=W,
                j_size=sh,
            )
            patch_meshes = {
                "inlet": inlet_upper,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "stepWall": step_wall,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "naca_airfoil":
            airfoil = MeshBuilder._build_naca0012_mesh(
                ox=ox, oy=oy, chord=config.airfoil_chord, aoa_deg=config.airfoil_aoa_deg, depth=W
            )
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": airfoil,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "ahmed_body":
            ahmed = MeshBuilder._build_ahmed_body_mesh(
                ox=ox, H=H, slant_deg=config.ahmed_slant_deg, depth=W
            )
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": ahmed,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "heatsink_cooling":
            fins = MeshBuilder._build_heatsink_mesh(L=L, H=H, depth=W, num_fins=config.num_fins)
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": fins,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "t_junction_mixer":
            bw = min(config.branch_width, L * 0.3)
            bx = L * 0.45
            branch_inlet = pv.Plane(
                center=(bx, H + 0.25, W / 2),
                direction=(0, 1, 0),
                i_size=bw,
                j_size=W,
            )
            branch_left = pv.Plane(center=(bx - bw / 2, H + 0.125, W / 2), direction=(-1, 0, 0), i_size=W, j_size=0.25)
            branch_right = pv.Plane(center=(bx + bw / 2, H + 0.125, W / 2), direction=(1, 0, 0), i_size=W, j_size=0.25)
            top_merged = top.merge(branch_left).merge(branch_right)
            patch_meshes = {
                "inlet": left_or_inlet,
                "inletBranch": branch_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top_merged,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type in ("venturi_nozzle", "non_newtonian_stenosis", "delaval_rocket_nozzle"):
            nx_pts = 50
            xs = np.linspace(0.0, L, nx_pts)
            constrict = (1.0 - config.throat_ratio) * 0.5 * H * np.exp(-((xs - 0.5 * L) / (0.18 * L)) ** 2)
            y_bot = constrict
            y_top = H - constrict

            pts_b = np.vstack([
                np.column_stack([xs, y_bot, np.zeros(nx_pts)]),
                np.column_stack([xs, y_bot, np.full(nx_pts, W)]),
            ])
            pts_t = np.vstack([
                np.column_stack([xs, y_top, np.zeros(nx_pts)]),
                np.column_stack([xs, y_top, np.full(nx_pts, W)]),
            ])
            faces = []
            for i in range(nx_pts - 1):
                faces.extend([4, i, i + 1, nx_pts + i + 1, nx_pts + i])
            venturi_bot = pv.PolyData(pts_b, faces).triangulate()
            venturi_top = pv.PolyData(pts_t, faces).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": venturi_bot,
                "topWall": venturi_top,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "supersonic_wedge":
            x_ramp = 0.3 * L
            y_ramp = min(H * 0.45, (L - x_ramp) * np.tan(np.radians(config.wedge_angle_deg)))
            xs = np.array([0.0, x_ramp, L])
            ys = np.array([0.0, 0.0, y_ramp])
            pts_b = np.vstack([
                np.column_stack([xs, ys, np.zeros(3)]),
                np.column_stack([xs, ys, np.full(3, W)]),
            ])
            faces = [4, 0, 1, 4, 3, 4, 1, 2, 5, 4]
            wedge_bot = pv.PolyData(pts_b, faces).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": wedge_bot,
                "topWall": top,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "porous_plug_channel":
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "rotating_mrf_mixer":
            impeller = MeshBuilder._build_mrf_impeller_mesh(L=L, H=H, depth=W)
            patch_meshes = {
                "leftWall": left_or_inlet,
                "rightWall": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": impeller,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "cyclone_swirl_separator":
            vortex_finder = MeshBuilder._build_cyclone_vortex_finder(L=L, H=H, depth=W)
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": vortex_finder,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "double_pipe_exchanger":
            inner_tube = pv.Cylinder(
                center=(0.5 * L, 0.5 * H, 0.5 * W),
                direction=(1, 0, 0),
                radius=0.18 * H,
                height=0.88 * L,
                resolution=32,
            ).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": inner_tube,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "lagrangian_particle_channel":
            baffle = pv.Box(
                bounds=(0.48 * L, 0.54 * L, 0.18 * H, 0.82 * H, 0.0, W)
            ).extract_surface(algorithm="dataset_surface").triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": baffle,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type in ("cavitating_hydrofoil", "dynamic_pitching_foil"):
            foil = MeshBuilder._build_naca0012_mesh(
                ox=ox, oy=oy, chord=config.airfoil_chord,
                aoa_deg=config.airfoil_aoa_deg, depth=W
            )
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": foil,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "acoustic_prism_channel":
            prism = pv.Box(
                bounds=(ox - r, ox + r, oy - r, oy + r, 0.0, W)
            ).extract_surface(algorithm="dataset_surface").triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": prism,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "flameholder_combustor":
            holder = pv.Cone(
                center=(ox, oy, 0.5 * W),
                direction=(-1, 0, 0),
                height=max(0.12, 2.2 * r),
                radius=max(0.06, 1.2 * r),
                resolution=24,
            ).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": holder,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "wind_turbine_actuator":
            rotor_disk = pv.Cylinder(
                center=(0.35 * L, 0.52 * H, 0.5 * W),
                direction=(1, 0, 0),
                radius=min(0.24 * H, 0.45 * W),
                height=0.04 * L,
                resolution=32,
            ).triangulate()
            tower = pv.Cylinder(
                center=(0.35 * L, 0.25 * H, 0.5 * W),
                direction=(0, 1, 0),
                radius=0.025 * H,
                height=0.50 * H,
                resolution=16,
            ).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": rotor_disk.merge(tower),
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "cht_cold_plate":
            solid_plate = pv.Box(
                bounds=(0.15 * L, 0.85 * L, 0.0, 0.14 * H, 0.0, W)
            ).extract_surface(algorithm="dataset_surface").triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": solid_plate,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "fsi_cantilever_channel":
            flap = pv.Box(
                bounds=(0.35 * L, 0.35 * L + 0.025 * L, 0.0, 0.50 * H, 0.0, W)
            ).extract_surface(algorithm="dataset_surface").triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": flap,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "species_plume_channel":
            stack = pv.Cylinder(
                center=(0.22 * L, 0.18 * H, 0.5 * W),
                direction=(0, 1, 0),
                radius=0.035 * L,
                height=0.36 * H,
                resolution=24,
            ).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": stack,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type == "overset_settling_column":
            body = pv.Cylinder(
                center=(0.5 * L, 0.62 * H, 0.5 * W),
                direction=(0, 0, 1),
                radius=max(r, 0.04),
                height=W,
                resolution=32,
            ).triangulate()
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": body,
                "frontAndBack": front_and_back,
            }
        elif config.domain_type in ("poiseuille_channel", "mhd_hartmann_channel") or r <= 0.0:
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "frontAndBack": front_and_back,
            }
        else:
            cylinder = pv.Cylinder(center=(ox, oy, W / 2), direction=(0, 0, 1), radius=r, height=W, resolution=32)
            patch_meshes = {
                "inlet": left_or_inlet,
                "outlet": right_or_outlet,
                "bottomWall": bottom,
                "topWall": top,
                "obstacle": cylinder,
                "frontAndBack": front_and_back,
            }

        # Merge any user-composed 3D CSG solid bodies into the obstacle patch
        if config.custom_bodies:
            prims = [
                CSGPrimitive(
                    name=str(b.get("name", "body")),
                    shape=str(b.get("shape", "cylinder")),
                    center=tuple(b.get("center", (0.5 * L, 0.5 * H, 0.5 * W))),
                    radius=float(b.get("radius", 0.05)),
                    dims=tuple(b.get("dims", (0.1, 0.1, W))),
                )
                for b in config.custom_bodies
            ]
            csg_mesh = CADSceneComposer.compose_custom_bodies(prims, W)
            if csg_mesh is not None:
                if "obstacle" in patch_meshes:
                    patch_meshes["obstacle"] = patch_meshes["obstacle"].merge(csg_mesh)
                else:
                    patch_meshes["obstacle"] = csg_mesh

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
