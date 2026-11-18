import os
import copy
import trimesh
import numpy as np
from rheo.taichi_compat import ti  # 使用兼容层
import pickle as pkl
from rheo.macros import *
from scipy.spatial.transform import Rotation
from rheo.utils.misc import *
from rheo.utils.mesh import *
import rheo.utils.geom as geom_utils

@ti.data_oriented
class Mesh:
    """
    Mesh class for loading and managing mesh objects with optional SDF collision.
    
    This class has been refactored to NOT normalize meshes by default. The mesh
    is loaded in its original coordinates and transformed by scale/euler/pos.
    SDF is computed directly on the scaled mesh for accurate collision detection.
    
    Parameters
    ----------
    file : str
        The mesh file name (must be .obj format)
    material : str
        Material name for color and friction lookup
    file_vis : str, optional
        Visualization mesh file name. If None, uses the same as `file`
    sdf_res : int
        Maximum SDF resolution. Default is 128.
    sdf_cell_size : float
        Target SDF cell size in meters. Default is 0.005.
    pos : tuple
        Initial position (x, y, z)
    euler : tuple
        Initial euler angles (x, y, z) in degrees
    scale : tuple
        Scale factors (x, y, z)
    softness : float
        Softness parameter for collision
    has_dynamics : bool
        Whether this mesh participates in collision detection
    normalize : bool
        DEPRECATED. Kept for backward compatibility. Normalization is no longer used.
    """
    def __init__(
            self,
            file,
            material,
            file_vis     = None,
            sdf_res      = 128,
            sdf_cell_size = 0.005,
            pos          = (0.0, 0.0, 0.0),
            euler        = (0.0, 0.0, 0.0),
            scale        = (1.0, 1.0, 1.0),
            softness     = 0,
            has_dynamics = False,
            normalize    = False,  # Deprecated, kept for backward compatibility
        ):
        self.pos            = eval_str(pos)
        self.euler          = eval_str(euler)
        self.scale          = eval_str(scale)
        self.raw_file       = file
        self.sdf_res        = sdf_res
        self.sdf_cell_size  = sdf_cell_size
        self.raw_file_vis   = file if file_vis is None else file_vis
        self.material       = eval_str(material)
        self.has_dynamics   = has_dynamics
        self.softness       = softness
        self.gl_renderer_id = None

        self.load_file()
        self.init_transform()

    def load_file(self):
        """Load mesh and SDF data from files."""
        # Process and cache mesh
        self.process_mesh()
        
        # Load the processed mesh
        self.mesh = trimesh.load(self.processed_file_path)
        self.raw_vertices = np.array(self.mesh.vertices, dtype=np.float32)
        self.raw_vertex_normals_np = np.array(self.mesh.vertex_normals, dtype=np.float32)
        self.faces_np = np.array(self.mesh.faces, dtype=np.int32).flatten()

        self.n_vertices = len(self.raw_vertices)
        self.n_faces = len(self.faces_np)

        # Load color
        vcolor_path = self.raw_file_path.replace('obj', 'vcolor')
        if os.path.exists(vcolor_path):
            self.colors_np = pkl.load(open(vcolor_path, 'rb')).astype(np.float32)
        else:
            # If vcolor file does not exist, get color based on material
            self.colors_np = np.tile([COLOR[self.material]], [self.n_vertices, 1]).astype(np.float32)

        if self.has_dynamics:
            # Load SDF data
            self.friction = FRICTION[self.material]
            sdf_data = pkl.load(open(self.processed_sdf_path, 'rb'))
            self.sdf_voxels_np = sdf_data['voxels'].astype(DTYPE_NP)
            # Support both uniform and non-uniform SDF resolutions
            if 'sdf_res' in sdf_data:
                self.sdf_voxels_res = sdf_data['sdf_res']
            else:
                self.sdf_voxels_res = np.array(self.sdf_voxels_np.shape)
            # Use T_mesh_to_sdf (new format) or T_mesh_to_voxels (old format)
            if 'T_mesh_to_sdf' in sdf_data:
                self.T_mesh_to_voxels_np = sdf_data['T_mesh_to_sdf'].astype(DTYPE_NP)
            else:
                self.T_mesh_to_voxels_np = sdf_data['T_mesh_to_voxels'].astype(DTYPE_NP)

    def process_mesh(self):
        """
        Process mesh and generate SDF cache files.
        
        The mesh is processed by centering both visual and collision meshes around
        the collision mesh's center. This ensures they are aligned for accurate
        collision detection. No normalization (scaling to [-0.5, 0.5]) is performed.
        
        SDF is computed on the centered, scaled collision mesh.
        """
        self.raw_file_path = get_raw_mesh_path(self.raw_file)
        self.raw_file_vis_path = get_raw_mesh_path(self.raw_file_vis)
        
        # Use a new cache path that indicates centered (but not normalized) mesh
        # Format: {file}-{file_vis}-centered.obj
        processed_file = f"{self.raw_file.replace('.obj', '')}-{self.raw_file_vis.replace('.obj', '')}-centered.obj"
        self.processed_file_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_file)
        
        if self.has_dynamics:
            # Use the new dynamic SDF path format (includes scale to ensure recomputation when scale changes)
            self.processed_sdf_path = get_processed_sdf_path_dynamic(
                self.raw_file, self.sdf_cell_size, self.sdf_res, self.scale
            )

        # Process and save mesh - center around collision mesh's center
        if not os.path.exists(self.processed_file_path):
            print(f'===> Processing mesh(es) {self.raw_file_path} and vis {self.raw_file_vis_path}.')
            raw_mesh = load_mesh(self.raw_file_path)
            raw_mesh_vis = load_mesh(self.raw_file_vis_path)
            
            # Compute center from collision mesh (this aligns visual and collision meshes)
            collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
            
            # Center the visual mesh using the collision mesh's center
            centered_mesh_vis = raw_mesh_vis.copy()
            centered_mesh_vis.vertices = centered_mesh_vis.vertices - collision_center
            
            processed_mesh = cleanup_mesh(centered_mesh_vis)
            processed_mesh.export(self.processed_file_path)
            print(f'===> Processed mesh saved as {self.processed_file_path}.')

        # Generate SDF on the CENTERED, SCALED collision mesh
        if self.has_dynamics and not os.path.exists(self.processed_sdf_path):
            print(f'===> Computing SDF for {self.raw_file_path}. This might take minutes...')
            print(f'     Scale: {self.scale}, Resolution: {self.sdf_res}, Cell size: {self.sdf_cell_size}')
            print(f'     Target SDF file: {self.processed_sdf_path}')
            
            # Set environment variable to enable headless rendering
            import os as os_module
            os_module.environ['PYOPENGL_PLATFORM'] = 'egl'
            
            try:
                raw_mesh = load_mesh(self.raw_file_path)
                
                # Center the collision mesh
                collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
                centered_mesh = raw_mesh.copy()
                centered_mesh.vertices = centered_mesh.vertices - collision_center
                
                # Apply scale to the centered mesh before computing SDF
                scale = np.array(self.scale, dtype=DTYPE_NP)
                scaled_mesh = scale_mesh(cleanup_mesh(centered_mesh), scale)
                
                # Use the new dynamic SDF computation
                sdf_data = compute_sdf_data_dynamic(
                    scaled_mesh, 
                    sdf_cell_size=self.sdf_cell_size,
                    sdf_min_res=32,
                    sdf_max_res=self.sdf_res,
                    padding_ratio=0.2
                )

                pkl.dump(sdf_data, open(self.processed_sdf_path, 'wb'))
                print(f'===> SDF saved as {self.processed_sdf_path}.')
            except Exception as e:
                print(f'[ERROR] Failed to compute SDF: {e}')
                print(f'[HINT] Please pre-compute the SDF file offline using:')
                print(f'       python source/rheo/utils/precompute_sdf.py --file {self.raw_file} --scale {self.scale[0]} {self.scale[1]} {self.scale[2]} --sdf_res {self.sdf_res} --sdf_cell_size {self.sdf_cell_size}')
                raise

    def init_transform(self):
        """
        Initialize mesh transforms and Taichi fields.
        
        Since we no longer normalize, the workflow is simpler:
        1. Scale the raw vertices
        2. Apply rotation
        3. Apply translation
        
        For SDF, since it's already computed on the scaled mesh, we only need to
        account for the rotation and translation when querying.
        """
        scale = np.array(self.scale, dtype=DTYPE_NP)
        pos = np.array(self.pos, dtype=DTYPE_NP)
        quat = geom_utils.xyzw_to_wxyz(
            Rotation.from_euler('zyx', self.euler[::-1], degrees=True).as_quat().astype(DTYPE_NP)
        )

        # Apply initial transforms: scale -> rotation -> translation
        # Note: raw_vertices are from the non-normalized mesh
        T_scale = geom_utils.scale_to_T(scale)
        T_rot_trans = geom_utils.trans_quat_to_T(pos, quat)
        T_init = T_rot_trans @ T_scale
        
        self.init_vertices_np = geom_utils.transform_by_T_np(self.raw_vertices, T_init).astype(np.float32)
        self.init_vertices_np_flattened = self.init_vertices_np.flatten()

        # Only apply rotation to normals
        R_init = geom_utils.trans_quat_to_T(None, quat)
        self.init_vertex_normals_np = geom_utils.transform_by_T_np(
            self.raw_vertex_normals_np, R_init
        ).astype(np.float32)
        self.init_vertex_normals_np_flattened = self.init_vertex_normals_np.flatten()

        # Initialize Taichi fields
        self.init_vertices = ti.Vector.field(3, dtype=ti.f32, shape=(self.n_vertices))
        self.init_vertex_normals = ti.Vector.field(3, dtype=ti.f32, shape=(self.n_vertices))
        self.faces = ti.field(dtype=ti.i32, shape=(self.n_faces))
        self.colors = ti.Vector.field(self.colors_np.shape[1], dtype=ti.f32, shape=(self.n_vertices))

        self.init_vertices.from_numpy(self.init_vertices_np)
        self.init_vertex_normals.from_numpy(self.init_vertex_normals_np)
        self.faces.from_numpy(self.faces_np)
        self.colors.from_numpy(self.colors_np)

        # Store the 3x3 rotation derived from euler (and its inverse) so that
        # collision/region SDF queries can convert world coordinates back into
        # the un-rotated scaled-mesh frame the SDF was baked in.
        # NOTE: SDF is computed on the *scaled but un-rotated* mesh
        # (see process_mesh below), so the rotation must be undone explicitly
        # at query time — it is not part of T_mesh_to_voxels.
        R_init_np = T_rot_trans[:3, :3].astype(DTYPE_NP).copy()
        R_inv_init_np = R_init_np.T.copy()
        self._R_world_from_mesh_ti = ti.Matrix.field(3, 3, dtype=DTYPE_TI, shape=())
        self._R_mesh_from_world_ti = ti.Matrix.field(3, 3, dtype=DTYPE_TI, shape=())
        self._R_world_from_mesh_ti.from_numpy(R_init_np)
        self._R_mesh_from_world_ti.from_numpy(R_inv_init_np)

        if self.has_dynamics:
            # SDF was computed on scaled mesh, so we only need to account for rotation and translation
            # when transforming from world coordinates to SDF coordinates.
            #
            # World coord -> Scaled mesh coord: subtract (pos + per-env offset), then inverse rotate
            # Scaled mesh coord -> SDF coord: apply T_mesh_to_sdf
            #
            # The rot/trans transformation is applied explicitly in Static/Region
            # sdf() using _R_mesh_from_world_ti and _base_pos_ti; T_mesh_to_voxels
            # itself only encodes the scaled-mesh -> voxel mapping.

            # Get SDF voxels shape - handle both uniform and non-uniform cases
            if isinstance(self.sdf_voxels_res, np.ndarray):
                sdf_shape = tuple(self.sdf_voxels_res)
            else:
                sdf_shape = self.sdf_voxels_np.shape

            self.sdf_voxels = ti.field(dtype=DTYPE_TI, shape=sdf_shape)
            self.T_mesh_to_voxels = ti.Matrix.field(4, 4, dtype=DTYPE_TI, shape=())

            self.sdf_voxels.from_numpy(self.sdf_voxels_np)
            self.T_mesh_to_voxels.from_numpy(self.T_mesh_to_voxels_np)
