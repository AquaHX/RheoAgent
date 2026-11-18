#!/usr/bin/env python3
"""Preflight all materials, then generate one fixed target position per material.

The preflight runs with the target cup moved to a corner so it cannot steer the
stream.  It records first downward crossings of the receiver-height plane for
every lambda lane.  The generated plan is reviewed before the formal scan.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

from probe_common import load_material_defaults

DEFAULT_MATERIALS = [
    'water', 'honey', 'ketchup', 'mayonnaise', 'glucose-syrup', 'hand-sanitizer-gel',
    'carbopol-0.1wt', 'xanthan-0.5wt', 'glycerol-water-85wt',
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--materials', nargs='+', default=DEFAULT_MATERIALS)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--formal-output-root', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=1, help='preflight processes; default serial for GPU memory')
    parser.add_argument('--slip', type=float, nargs='+', default=[0., .005, .01, .02, .04, .07, .1])
    parser.add_argument('--omega', type=float, default=.2)
    parser.add_argument('--duration', type=float, default=7.85)
    parser.add_argument('--hold-s', type=float, default=20.)
    parser.add_argument('--plane-y', type=float, default=.176263809)
    parser.add_argument('--agent-pos', type=float, nargs=3)
    parser.add_argument('--reuse-complete', action='store_true', help='reuse matching completed preflights')
    parser.add_argument('--mpm-dt-safety-factor', type=float, default=.5)
    parser.add_argument('--particle-file', type=Path, help='initial fill npz; default is the 350 mL L2 asset')
    args = parser.parse_args(argv)
    if args.jobs < 1: parser.error('--jobs must be positive')
    materials = [load_material_defaults(name)['material_name'] for name in args.materials]
    if len(set(materials)) != len(materials): parser.error('duplicate materials/aliases')
    root = args.output_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    formal = args.formal_output_root.resolve()
    script = Path(__file__).with_name('run_receiver_mass_probe.py')
    particle_file = str(args.particle_file.resolve()) if args.particle_file else None
    if particle_file is None:
        from rheo_env.pouring.pouring_env_cfg import POURING_PARTICLE_ASSETS
        expected_particle_file = POURING_PARTICLE_ASSETS[128]
    else:
        expected_particle_file = particle_file
    def run_material(material):
        out = root/material
        meta_path = out/'metadata.json'
        if args.reuse_complete and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if (meta.get('status') == 'complete' and 'landing_preflight' in meta
                and meta['omega_requested_rad_s'] == args.omega and meta['duration_requested_s'] == args.duration
                and meta['hold_s_requested'] == args.hold_s and meta['slip_lengths_m'] == args.slip
                and abs(meta['landing_preflight'][0]['landing_plane_y_m']-args.plane_y) < 1e-9
                and meta['particle_init_file'] == expected_particle_file
                and (args.agent_pos is None or meta['agent_pos'] == args.agent_pos)):
                expected = load_material_defaults(material)
                if all(meta['material'][key] == expected[key] for key in ('K','rho','tau_y','n')):
                    print(f'[preflight] reuse {material}', flush=True)
                    return material, out
            raise ValueError(f'{material}: saved preflight differs from requested protocol or parameters')
        command = [sys.executable, '-u', str(script), '--material', material,
                   '--output-dir', str(out), '--omega', str(args.omega), '--duration', str(args.duration),
                   '--hold-s', str(args.hold_s), '--landing-plane-y', str(args.plane_y),
                   '--slip', *map(str, args.slip), '--mpm-dt-safety-factor', str(args.mpm_dt_safety_factor), '--headless']
        if args.agent_pos is not None: command += ['--agent-pos', *map(str, args.agent_pos)]
        if particle_file is not None: command += ['--particle-file', particle_file]
        log = root/(material+'.log')
        print(f'[preflight] {material}: {" ".join(command)}', flush=True)
        with log.open('x') as handle:
            code = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT).returncode
        if code: raise RuntimeError(f'preflight failed for {material}; see {log}')
        return material, out
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        outputs = list(pool.map(run_material, materials))
    from landing_plan import write_plan
    plan_path = formal/'target_plan.json'
    plan = write_plan(root, [out for _,out in outputs], plan_path)
    for material, item in plan['materials'].items():
        print(f"[preflight] {material}: coverage_ok={item['coverage_ok']}; target={item['target_pos']}; radius={item['receiver_radius_m']:.5f} m", flush=True)
    print(f'[preflight] target plan written to {plan_path}', flush=True)


if __name__ == '__main__': main()
