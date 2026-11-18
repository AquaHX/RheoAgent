#!/usr/bin/env python3
# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""
Precompute SDF files for meshes with specific scales.

This tool allows you to precompute SDF files offline to avoid OpenGL issues
during runtime. It supports both Static and Region meshes.

Usage:
    # For Static mesh:
    python source/rheo/utils/precompute_sdf.py --file glass.obj --scale 0.8 1.2 0.8 --sdf_res 512 --sdf_cell_size 0.001

    # For Region mesh:
    python source/rheo/utils/precompute_sdf.py --file glass_close.obj --scale 0.8 1.2 0.8 --sdf_res 128 --sdf_cell_size 0.003 --region
"""

import argparse
import os
import sys
import numpy as np
import pickle as pkl

# Add source directory to path
source_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..'))
sys.path.insert(0, source_dir)

from rheo.utils.mesh import (
    get_raw_mesh_path, 
    get_asset_dir, 
    load_mesh, 
    cleanup_mesh,
    scale_mesh, 
    compute_sdf_data_dynamic,
    get_processed_sdf_path_dynamic,
    get_processed_sdf_path_region,
)
from rheo.macros import DTYPE_NP


def get_args():
    parser = argparse.ArgumentParser(
        description='Precompute SDF files for meshes with specific scales',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--file', type=str, required=True,
                        help='Mesh filename (e.g., glass.obj, glass_close.obj)')
    parser.add_argument('--scale', type=float, nargs=3, default=[1.0, 1.0, 1.0],
                        help='Scale factors (sx sy sz), default: 1.0 1.0 1.0')
    parser.add_argument('--sdf_res', type=int, default=128,
                        help='Maximum SDF resolution, default: 128')
    parser.add_argument('--sdf_cell_size', type=float, default=0.003,
                        help='SDF cell size in meters, default: 0.003')
    parser.add_argument('--region', action='store_true',
                        help='Generate Region SDF (uses region-* naming)')
    parser.add_argument('--file_vis', type=str, default=None,
                        help='Visual mesh filename (optional, defaults to --file)')
    parser.add_argument('--force', action='store_true',
                        help='Force regeneration even if SDF file exists')
    
    return parser.parse_args()


def main():
    args = get_args()
    
    # Enable headless rendering
    os.environ['PYOPENGL_PLATFORM'] = 'egl'
    
    # Prepare file paths
    raw_file = args.file
    raw_file_vis = args.file_vis if args.file_vis else raw_file
    scale = tuple(args.scale)
    
    print("=" * 80)
    print("RheoAgent SDF Precomputation Tool")
    print("=" * 80)
    print(f"Mesh file:       {raw_file}")
    print(f"Scale:           {scale}")
    print(f"SDF resolution:  {args.sdf_res}")
    print(f"SDF cell size:   {args.sdf_cell_size}")
    print(f"Mode:            {'Region' if args.region else 'Static'}")
    print("=" * 80)
    
    # Get file paths
    raw_file_path = get_raw_mesh_path(raw_file)
    raw_file_vis_path = get_raw_mesh_path(raw_file_vis)
    
    if not os.path.exists(raw_file_path):
        print(f"[ERROR] Mesh file not found: {raw_file_path}")
        return 1
    
    # Process centered mesh (if not exists)
    processed_file = f"{raw_file.replace('.obj', '')}-{raw_file_vis.replace('.obj', '')}-centered.obj"
    processed_file_path = os.path.join(get_asset_dir(), 'meshes', 'processed', processed_file)
    
    if not os.path.exists(processed_file_path):
        print(f"\n[Step 1] Processing centered mesh...")
        print(f"  Input:  {raw_file_path}")
        print(f"  Output: {processed_file_path}")
        
        raw_mesh = load_mesh(raw_file_path)
        raw_mesh_vis = load_mesh(raw_file_vis_path)
        
        # Center around collision mesh's center
        collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
        
        centered_mesh_vis = raw_mesh_vis.copy()
        centered_mesh_vis.vertices = centered_mesh_vis.vertices - collision_center
        
        processed_mesh = cleanup_mesh(centered_mesh_vis)
        processed_mesh.export(processed_file_path)
        print(f"  ✓ Centered mesh saved")
    else:
        print(f"\n[Step 1] Centered mesh already exists: {processed_file_path}")
    
    # Get SDF path based on mode
    if args.region:
        processed_sdf_path = get_processed_sdf_path_region(
            raw_file, args.sdf_cell_size, args.sdf_res, scale
        )
    else:
        processed_sdf_path = get_processed_sdf_path_dynamic(
            raw_file, args.sdf_cell_size, args.sdf_res, scale
        )
    
    # Check if SDF exists
    if os.path.exists(processed_sdf_path) and not args.force:
        print(f"\n[Step 2] SDF file already exists: {processed_sdf_path}")
        print(f"  Use --force to regenerate")
        return 0
    
    # Compute SDF
    print(f"\n[Step 2] Computing SDF (this may take several minutes)...")
    print(f"  Output: {processed_sdf_path}")
    
    try:
        # Load and center collision mesh
        raw_mesh = load_mesh(raw_file_path)
        collision_center = (raw_mesh.vertices.max(0) + raw_mesh.vertices.min(0)) / 2
        centered_mesh = raw_mesh.copy()
        centered_mesh.vertices = centered_mesh.vertices - collision_center
        
        # Apply scale
        scale_array = np.array(scale, dtype=DTYPE_NP)
        scaled_mesh = scale_mesh(cleanup_mesh(centered_mesh), scale_array)
        
        print(f"  Mesh vertices: {len(scaled_mesh.vertices)}")
        print(f"  Mesh faces:    {len(scaled_mesh.faces)}")
        print(f"  Mesh bounds:   {scaled_mesh.bounds}")
        
        # Compute SDF
        sdf_data = compute_sdf_data_dynamic(
            scaled_mesh,
            sdf_cell_size=args.sdf_cell_size,
            sdf_min_res=32,
            sdf_max_res=args.sdf_res,
            padding_ratio=0.2
        )
        
        print(f"  SDF shape:     {sdf_data['voxels'].shape}")
        print(f"  SDF min/max:   {sdf_data['voxels'].min():.4f} / {sdf_data['voxels'].max():.4f}")
        print(f"  Actual cell:   {sdf_data['sdf_cell_size']:.6f}")
        
        # Save SDF
        pkl.dump(sdf_data, open(processed_sdf_path, 'wb'))
        print(f"  ✓ SDF saved successfully")
        
        print("\n" + "=" * 80)
        print("SUCCESS: SDF precomputation completed")
        print("=" * 80)
        
        return 0
        
    except Exception as e:
        print(f"\n[ERROR] Failed to compute SDF: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    sys.exit(main())

