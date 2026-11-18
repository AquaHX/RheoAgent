import os

# Enable headless OpenGL rendering for mesh_to_sdf (must be set before importing pyrender)
# Try EGL first, fall back to osmesa
if 'DISPLAY' not in os.environ or not os.environ.get('DISPLAY'):
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import trimesh
import numpy as np
from .misc import *
from mesh_to_sdf import mesh_to_sdf

def get_raw_mesh_path(file):
    assert file.endswith('.obj')
    return os.path.join(get_asset_dir(), 'meshes', 'raw', file)

def get_processed_mesh_path(file, file_vis):
    assert file.endswith('.obj') and file_vis.endswith('.obj')
    processed_file      = f"{file.replace('.obj', '')}-{file_vis.replace('.obj', '')}.obj"
    processed_file_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_file)
    return processed_file_path

def get_processed_sdf_path(file, sdf_res):
    assert file.endswith('.obj')
    processed_sdf = f"{file.replace('.obj', '')}-{sdf_res}.sdf"
    processed_sdf_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_sdf)
    return processed_sdf_path

def get_processed_sdf_path_region(file, sdf_cell_size, sdf_max_res, scale=None):
    """Get path for region SDF cache file.
    
    Naming convention: region-{filename}-{cell_size}-{max_res}_s{scale}.sdf
    This matches the pre-computed region SDF files.
    """
    assert file.endswith('.obj')
    # Use cell size format: 0.003 -> 0p0030
    cell_size_str = f"{sdf_cell_size:.4f}".replace('.', 'p')
    
    # Keep enough precision to distinguish nearby scales such as 0.03 and
    # 0.033, while preserving existing cache names for round values.
    if scale is not None:
        scale = tuple(scale) if hasattr(scale, '__iter__') else (scale, scale, scale)
        scale_values = [f"{float(value):.6f}".rstrip('0').rstrip('.') for value in scale]
        scale_str = f"_s{'x'.join(scale_values)}"
    else:
        scale_str = ""
    
    processed_sdf = f"region-{file.replace('.obj', '')}-{cell_size_str}-{sdf_max_res}{scale_str}.sdf"
    processed_sdf_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_sdf)
    return processed_sdf_path

def get_voxelized_mesh_path(file, voxelize_res):
    assert file.endswith('.obj')
    return os.path.join(get_asset_dir(), 'meshes', 'voxelized', f"{file.replace('.obj', '')}-{voxelize_res}.vox")

def load_mesh(file):
    return trimesh.load(file, force='mesh', skip_texture=True)

def normalize_mesh(mesh, mesh_actual=None):
    '''
    Normalize mesh_dict to [-0.5, 0.5] using size of mesh_dict_actual.
    '''
    if mesh_actual is None:
        mesh_actual = mesh

    scale  = (mesh_actual.vertices.max(0) - mesh_actual.vertices.min(0)).max()
    center = (mesh_actual.vertices.max(0) + mesh_actual.vertices.min(0))/2

    normalized_mesh = mesh.copy()
    normalized_mesh.vertices -= center
    normalized_mesh.vertices /= scale
    return normalized_mesh

def scale_mesh(mesh, scale):
    scale = np.array(scale)
    return trimesh.Trimesh(
        vertices = mesh.vertices * scale,
        faces    = mesh.faces,
    )

def cleanup_mesh(mesh):
    '''
    Retain only mesh's vertices, faces, and normals.
    '''
    return trimesh.Trimesh(
        vertices       = mesh.vertices,
        faces          = mesh.faces,
        vertex_normals = mesh.vertex_normals,
        face_normals   = mesh.face_normals,
    )

def compute_sdf_data(mesh, res):
    '''
    Convert mesh to sdf voxels and a transformation matrix from mesh frame to voxel frame.
    DEPRECATED: Use compute_sdf_data_dynamic() for non-normalized meshes.
    '''
    scan_count = int(res / 64 * 100)
    scan_resolution = 400
    voxels_radius = 0.6
    x = np.linspace(-voxels_radius, voxels_radius, res)
    y = np.linspace(-voxels_radius, voxels_radius, res)
    z = np.linspace(-voxels_radius, voxels_radius, res)
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    query_points = np.stack([X, Y, Z], axis=-1).reshape((-1, 3))

    voxels = mesh_to_sdf(mesh, query_points, scan_count=scan_count, scan_resolution=scan_resolution, normal_sample_count=11)
    voxels = voxels.reshape([res, res, res])

    T_mesh_to_voxels = np.eye(4)
    T_mesh_to_voxels[:3, :3] *= (res - 1) / (voxels_radius * 2)
    T_mesh_to_voxels[:3, 3] = (res - 1) / 2

    sdf_data = {
        'voxels': voxels,
        'T_mesh_to_voxels': T_mesh_to_voxels,
    }
    return sdf_data


def compute_sdf_data_dynamic(mesh, sdf_cell_size=0.005, sdf_min_res=32, sdf_max_res=256, padding_ratio=0.2):
    """
    Compute SDF based on mesh bounding box without normalization.
    
    This is the recommended method for computing SDF, as it preserves the original
    mesh coordinates and avoids the issues with normalization during position reset.
    
    Reference: Genesis rigid_geom.py
    
    Parameters
    ----------
    mesh : trimesh.Trimesh
        The input mesh (in original coordinates, not normalized)
    sdf_cell_size : float
        Target size of each SDF grid cell in meters. Default is 0.005.
    sdf_min_res : int
        Minimum resolution of the SDF grid. Default is 32.
    sdf_max_res : int
        Maximum resolution of the SDF grid. Default is 256.
    padding_ratio : float
        Padding ratio around the mesh bounding box. Default is 0.2 (20%).
    
    Returns
    -------
    dict
        Dictionary containing:
        - 'voxels': np.ndarray of shape (res_x, res_y, res_z) with SDF values
        - 'T_mesh_to_sdf': 4x4 transformation matrix from mesh frame to SDF frame
        - 'sdf_res': np.ndarray of shape (3,) with resolution in each dimension
        - 'sdf_cell_size': actual cell size used
        - 'center': center of the SDF grid in mesh coordinates
    """
    # Compute mesh bounding box
    lower = mesh.vertices.min(axis=0)
    upper = mesh.vertices.max(axis=0)
    center = (upper + lower) / 2.0
    extents = upper - lower
    
    # Compute grid size with padding
    # padding is applied uniformly in all directions
    grid_size = extents * (1.0 + padding_ratio)
    
    # Adjust cell size to keep resolution within bounds
    # Use the maximum extent to determine the cell size
    max_extent = grid_size.max()
    min_extent = grid_size.min()
    
    # Clamp cell size to ensure resolution is within [sdf_min_res, sdf_max_res]
    cell_size_for_max_res = max_extent / (sdf_max_res - 1)
    cell_size_for_min_res = min_extent / max(sdf_min_res - 1, 2)
    actual_cell_size = np.clip(sdf_cell_size, cell_size_for_max_res, cell_size_for_min_res)
    
    # Compute resolution for each dimension
    sdf_res = np.ceil(grid_size / actual_cell_size).astype(np.int32) + 1
    sdf_res = np.clip(sdf_res, sdf_min_res, sdf_max_res)
    
    # Recompute grid size based on actual resolution (round up to cell boundaries)
    grid_size = (sdf_res - 1) * actual_cell_size
    halfsize = grid_size / 2.0
    
    # Compute voxel bounds
    voxel_lower = center - halfsize
    voxel_upper = center + halfsize
    
    # Generate query points
    x = np.linspace(voxel_lower[0], voxel_upper[0], sdf_res[0])
    y = np.linspace(voxel_lower[1], voxel_upper[1], sdf_res[1])
    z = np.linspace(voxel_lower[2], voxel_upper[2], sdf_res[2])
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    query_points = np.stack([X, Y, Z], axis=-1).reshape((-1, 3))
    
    # Compute SDF values using mesh_to_sdf
    # Adjust scan parameters based on resolution
    max_res = sdf_res.max()
    scan_count = int(max_res / 64 * 100)
    scan_resolution = 400
    
    voxels = mesh_to_sdf(mesh, query_points, scan_count=scan_count, 
                         scan_resolution=scan_resolution, normal_sample_count=11)
    voxels = voxels.reshape(sdf_res)
    
    # Compute transformation matrix from mesh frame to SDF frame
    # This transforms a point in mesh coordinates to SDF voxel indices
    # T_mesh_to_sdf = T_centered_to_sdf @ T_mesh_to_centered
    T_mesh_to_centered = np.eye(4)
    T_mesh_to_centered[:3, 3] = -center
    
    T_centered_to_sdf = np.eye(4)
    T_centered_to_sdf[:3, :3] = np.diag((sdf_res - 1) / grid_size)
    T_centered_to_sdf[:3, 3] = (sdf_res - 1) / 2.0
    
    T_mesh_to_sdf = T_centered_to_sdf @ T_mesh_to_centered
    
    sdf_data = {
        'voxels': voxels,
        'T_mesh_to_sdf': T_mesh_to_sdf,
        'sdf_res': sdf_res,
        'sdf_cell_size': actual_cell_size,
        'center': center,
    }
    return sdf_data


def get_processed_sdf_path_dynamic(file, sdf_cell_size, sdf_max_res, scale=None):
    """Get path for dynamically computed SDF cache file.
    
    The filename includes scale to ensure SDF is recomputed when scale changes.
    """
    assert file.endswith('.obj')
    # Use cell size, max res, and scale in filename
    cell_size_str = f"{sdf_cell_size:.4f}".replace('.', 'p')
    
    # Include scale in filename to avoid using cached SDF with wrong scale
    if scale is not None:
        scale = tuple(scale) if hasattr(scale, '__iter__') else (scale, scale, scale)
        scale_str = f"_s{scale[0]:.2f}x{scale[1]:.2f}x{scale[2]:.2f}".replace('.', 'p')
    else:
        scale_str = ""
    
    processed_sdf = f"{file.replace('.obj', '')}-dyn-{cell_size_str}-{sdf_max_res}{scale_str}.sdf"
    processed_sdf_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_sdf)
    return processed_sdf_path

def voxelize_mesh(file, res):
    '''
    Normalize mesh to [-0.5, 0.5] and then voxelize.
    '''
    raw_mesh        = load_mesh(file)
    normalized_mesh = cleanup_mesh(normalize_mesh(raw_mesh))
    voxelized_mesh  = normalized_mesh.voxelized(pitch=1.0/res).fill()
    return voxelized_mesh
