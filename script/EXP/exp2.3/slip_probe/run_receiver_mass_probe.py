#!/usr/bin/env python3
"""Parallel ideal-spin receiver inventory probe; headless unless --render/--video."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / 'source'))
sys.path.insert(0, str(ROOT / 'script'))
from probe_common import apply_physics_params, resolve_material_parameters, write_csv
from spin_protocol import build_spin_protocol, duration_steps, observed_spin

DEFAULT_SLIPS = [0., .005, .01, .02, .04, .07, .1]


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', type=Path, required=True)
    ap.add_argument('--material', help='material table name/constant; omit only with all four HB parameters')
    for name in ['K', 'rho', 'tau-y', 'n']:
        ap.add_argument('--'+name, type=float)
    ap.add_argument('--parameter-note', default='', help='measurement/temperature/source note')
    ap.add_argument('--slip', type=float, nargs='+', default=DEFAULT_SLIPS)
    ap.add_argument('--omega', type=float, default=.2, help='positive magnitude, rad/s')
    ap.add_argument('--duration', type=float, default=7.85)
    ap.add_argument('--yaw-direction', choices=['clockwise', 'counterclockwise'], default='clockwise')
    ap.add_argument('--hold-s', type=float, default=60.)
    ap.add_argument('--stop-when-all-captured', action='store_true',
                    help='finish after every lane holds 100%% of initial fill continuously for 5 s')
    ap.add_argument('--settle-s', type=float, default=0.)
    ap.add_argument('--rim-margin-cells', type=float, default=0.)
    ap.add_argument('--wall-subgrid-coefficient', type=float, default=None)
    ap.add_argument('--mpm-dt-safety-factor', type=float, default=1.0,
                    help='MPM explicit stability factor; lower values use more substeps')
    ap.add_argument('--agent-pos', type=float, nargs=3)
    ap.add_argument('--target-pos', type=float, nargs=3)
    ap.add_argument('--particle-file', type=Path,
                    help='initial fill npz from generate_pour_target.py; default is the 350 mL L2 asset')
    ap.add_argument('--mpm-grid-size', type=int, choices=(64, 96, 128, 256),
                    help='MPM resolution; choose the grid used to generate --particle-file')
    ap.add_argument('--mpm-liquid-j-bounds', type=float, nargs=2, metavar=('MIN', 'MAX'),
                    help='clamp the liquid volume ratio J (e.g. 0.5 2): isolated yield-stress droplets reach J<=0 and NaN '
                         'on the 1/128 m grid; omitted keeps J free')
    ap.add_argument('--landing-plane-y', type=float, help='preflight: record first downward crossings at this height')
    ap.add_argument('--seed', type=int, default=42)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--headless', action='store_true', help='default; no renderer')
    mode.add_argument('--render', action='store_true', help='single-lane direction/geometry check')
    mode.add_argument('--video', action='store_true', help='single-lane window and MP4')
    args = ap.parse_args(argv)
    for key in ['hold_s', 'settle_s', 'rim_margin_cells']:
        if not np.isfinite(getattr(args, key)) or getattr(args, key) < 0:
            ap.error(f'{key} must be finite and non-negative')
    for key in ('agent_pos', 'target_pos'):
        if getattr(args, key) is not None and not np.all(np.isfinite(getattr(args, key))):
            ap.error(f'{key} must contain finite coordinates')
    if not np.isfinite(args.mpm_dt_safety_factor) or args.mpm_dt_safety_factor <= 0:
        ap.error('--mpm-dt-safety-factor must be finite and positive')
    if args.particle_file is not None:
        args.particle_file = args.particle_file.expanduser().resolve()
        if not args.particle_file.is_file():
            ap.error(f'--particle-file not found: {args.particle_file}')
    if not args.slip or any(not np.isfinite(v) or v < 0 for v in args.slip) or len(set(args.slip)) != len(args.slip):
        ap.error('--slip requires distinct finite non-negative values')
    if (args.render or args.video) and len(args.slip) != 1:
        ap.error('--render/--video requires exactly one --slip')
    build_spin_protocol(args.omega, args.duration, args.yaw_direction)
    resolve_material_parameters(args)
    return args


def run(args):
    import gymnasium as gym
    from rheo import init_taichi
    from rheo.utils.misc import set_headless_mode, set_random_seed
    from rheo_env.pouring import PouringEnvCfg
    from pour_constant_spin import step_without_auto_reset
    from receiver_observer import ReceiverObserver

    material = resolve_material_parameters(args)
    out = args.output_dir.expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'output directory is not empty: {out}')
    out.mkdir(parents=True, exist_ok=True)
    headless = not (args.render or args.video)
    set_random_seed(args.seed)
    set_headless_mode(headless)
    init_taichi(num_envs=len(args.slip))
    cfg = PouringEnvCfg()
    if args.mpm_grid_size not in (None, 64):
        # 诊断用：论文策略在 1/64 m 网格上训练；其它分辨率需配套 --particle-file
        if args.particle_file is None:
            raise ValueError("--mpm-grid-size other than 64 needs a matching --particle-file")
        cfg.mpm_grid_cell_size = 1.0 / args.mpm_grid_size
    cfg.domain_randomization.sampling_method = 'fixed'
    cfg.mpm_dt_safety_factor = args.mpm_dt_safety_factor
    if args.mpm_liquid_j_bounds is not None:
        cfg.mpm_liquid_j_bounds = tuple(args.mpm_liquid_j_bounds)
    cfg.actions.randomize_agent_pos = False
    cfg.scene.randomize_target_pos = False
    cfg.observations.policy.include_physics_params = False
    cfg.observations.policy.exclude_physics_params = []
    cfg.terminations.pour_over.func = None
    scales = list(cfg.actions.action_scale_v)
    scales[5] = args.omega
    cfg.actions.action_scale_v = tuple(scales)
    if args.agent_pos is not None:
        cfg.actions.init_pos = tuple(args.agent_pos)
        cfg.actions.boundary_lower = tuple(np.minimum(cfg.actions.boundary_lower, np.asarray(args.agent_pos)-1e-6))
        cfg.actions.boundary_upper = tuple(np.maximum(cfg.actions.boundary_upper, np.asarray(args.agent_pos)+1e-6))
    if args.target_pos is not None:
        cfg.scene.statics[0].pos = tuple(args.target_pos)
    if args.particle_file is not None:
        cfg.scene.bodies[0].file = str(args.particle_file)
    if args.landing_plane_y is not None:
        # Preflight target is deliberately away from the stream; measure the
        # free-flight landing pattern before selecting the receiving position.
        cfg.scene.statics[0].pos = (.8, cfg.scene.statics[0].pos[1], .8)
    if args.wall_subgrid_coefficient is not None:
        if not np.isfinite(args.wall_subgrid_coefficient) or args.wall_subgrid_coefficient < 0:
            raise ValueError('--wall-subgrid-coefficient must be non-negative and finite')
        cfg.actions.kinematic_boundary_subgrid_diffusion_coefficient = args.wall_subgrid_coefficient
    cfg.__post_init__()
    env = gym.make('Pouring-v0', num_envs=len(args.slip), seed=args.seed, device='cuda',
                   material='WATER', render_mode=None if headless else 'human', cfg=cfg)
    records = [[] for _ in args.slip]
    meta = dict(status='initializing', created_at=datetime.now(timezone.utc).isoformat(),
                material=material, parameter_note=args.parameter_note, seed=args.seed, headless=headless)
    landing = None
    try:
        base = env.unwrapped
        base.reset()
        sim = base.taichi_env.simulator
        dt = float(sim.dt) * sim.n_substeps * base.decimation
        protocol = build_spin_protocol(args.omega, args.duration, args.yaw_direction, dt)
        settle_steps, hold_steps = [duration_steps(v, dt) for v in [args.settle_s, args.hold_s]]
        n_steps = settle_steps + protocol.spin_steps + hold_steps
        params = np.array([[material['K'], material['rho'], material['tau_y'], material['n'], s]
                           for s in args.slip], dtype=np.float32)
        apply_physics_params(base, np.arange(len(args.slip)), params)
        initial = sim.get_rl_state(device='cuda')
        x0, used0 = initial['x'].cpu().numpy(), initial['used'].cpu().numpy()
        for e in range(1, len(args.slip)):
            np.testing.assert_array_equal(x0[e], x0[0])
            np.testing.assert_array_equal(used0[e], used0[0])
        obs = ReceiverObserver(base, args.rim_margin_cells)
        landing = None
        if args.landing_plane_y is not None:
            from landing_observer import LandingObserver
            landing = LandingObserver(base, args.landing_plane_y, out/"landing_crossings.npz")
            meta['preflight_sink'] = 'Particles are deactivated after sampled first downward plane crossing; no receiver contact is modeled.'
        spin_end = (settle_steps + protocol.spin_steps) * dt
        meta.update(obs.metadata())
        version = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        diff = subprocess.run(['git', 'diff', '--binary', 'HEAD'], cwd=ROOT, capture_output=True, check=True).stdout
        meta.update(status='running', git_commit=version, tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    source_files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                         for p in HERE.glob('*.py')},
                    material_table_sha256=hashlib.sha256((ROOT/'source/rheo/macros.py').read_bytes()).hexdigest(),
                    control_dt_s=dt, physics_dt_s=float(sim.dt), dx_m=float(sim.dx),
                    mpm_grid_size=int(round(1.0 / cfg.mpm_grid_cell_size)),
                    rotation_axis_world=[0, 0, 1], yaw_direction=protocol.direction,
                    direction_convention='clockwise = negative world-z rotation, viewed from +z toward origin; y is up',
                    omega_requested_rad_s=args.omega, omega_signed_rad_s=protocol.signed_omega_rad_s,
                    duration_requested_s=args.duration, duration_executed_s=protocol.executed_duration_s,
                    angle_requested_rad=protocol.signed_omega_rad_s*args.duration,
                    angle_executed_rad=protocol.total_angle_rad, spin_end_s=spin_end,
                    settle_s_requested=args.settle_s, settle_s_executed=settle_steps*dt,
                    hold_s_requested=args.hold_s, hold_s_executed=hold_steps*dt,
                    wall_subgrid_coefficient=cfg.actions.kinematic_boundary_subgrid_diffusion_coefficient,
                    mpm_dt_safety_factor=cfg.mpm_dt_safety_factor,
                    mpm_liquid_j_bounds=getattr(cfg, 'mpm_liquid_j_bounds', None),
                    agent_pos=list(cfg.actions.init_pos), target_pos=list(cfg.scene.statics[0].pos),
                    source_mesh=cfg.actions.mesh_file, source_mesh_scale=list(cfg.actions.mesh_scale),
                    particle_init_file=cfg.scene.bodies[0].file,
                    particle_init_sha256=hashlib.sha256((ROOT/cfg.scene.bodies[0].file).read_bytes()).hexdigest(),
                    initial_particle_counts=np.count_nonzero(used0, axis=1).tolist(),
                    slip_lengths_m=args.slip, initial_lanes_identical=True)
        (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        if args.video:
            base.start_video_recording(fps=30, speed=1.)
        def sample(step, phase):
            if landing:
                landing_event = landing.sample()
                landing.deactivate_crossed(landing_event)
            for e, row in enumerate(obs.sample(step*dt, step*dt-spin_end, phase, step)):
                row.update(row=e, slip_m=args.slip[e],
                           command_omega_z_rad_s=protocol.signed_omega_rad_s if phase == 'motion' else 0.)
                records[e].append(row)
        sample(0, 'initial')
        meta['initial_fill_mass_g'] = [rows[0]['fill_mass_g'] for rows in records]
        start = time.monotonic()
        full_capture_steps = 0
        for k in range(1, n_steps+1):
            j = k-1-settle_steps
            phase = 'settle' if j < 0 else 'motion' if j < protocol.spin_steps else 'hold'
            command = protocol.action if phase == 'motion' else np.zeros(6, np.float32)
            _, _, _, _, info = step_without_auto_reset(base, np.repeat(command[None], len(args.slip), axis=0), check_terminations=False)
            if info.get('invalid_envs'):
                raise RuntimeError(f'invalid physics in lanes {info["invalid_envs"]} at step {k}')
            sample(k, phase)
            if args.stop_when_all_captured and phase == 'hold':
                full = all(abs(rows[-1]['receiver_mass_pct']-100.) <= 1e-6
                           and abs(rows[-1]['mass_conservation_pct']-100.) <= 1e-4 for rows in records)
                full_capture_steps = full_capture_steps+1 if full else 0
                if full_capture_steps >= duration_steps(5., dt):
                    meta['stop_reason'] = 'all_lanes_fully_captured_for_5s'
                    print(f'[receiver-probe] all material captured and held for 5 s at step {k}', flush=True)
                    break
            if k % 50 == 0 or k == n_steps:
                print(f'[receiver-probe] {k}/{n_steps} steps, wall {time.monotonic()-start:.1f}s', flush=True)
        meta['status'] = 'complete'
        meta['hold_s_executed'] = max(0., (k-settle_steps-protocol.spin_steps)*dt)
        meta.setdefault('stop_reason', 'requested_hold_completed')
        meta['observed_final_receiver_mass_pct'] = [records[e][-1]['receiver_mass_pct'] for e in range(len(records))]
        meta['observed_final_mass_conservation_pct'] = [records[e][-1]['mass_conservation_pct'] for e in range(len(records))]
        measured = [observed_spin(rows) for rows in records]
        meta['observed_spin_angle_rad'] = [m['angle_rad'] for m in measured]
        meta['observed_spin_omega_rad_s'] = [m['mean_omega_rad_s'] for m in measured]
        meta['observed_angle_error_rad'] = [m['angle_rad']-protocol.total_angle_rad for m in measured]
        if landing:
            meta['landing_preflight'] = landing.summary()
        meta['capture_diagnostics'] = [
            dict(slip_m=slip,
                 max_uncaptured_below_rim_g=max(r['receiver_uncaptured_below_rim_g'] for r in rows),
                 crossed_outside_before_entry_g=rows[-1]['receiver_crossed_outside_before_entry_g'],
                 final_entered_now_outside_g=rows[-1]['receiver_entered_now_outside_g'])
            for slip, rows in zip(args.slip, records)]
        if args.video:
            from pour_constant_spin import save_video
            from types import SimpleNamespace
            save_video(env, SimpleNamespace(output=str(out/'rollout.mp4'), video_fps=30, material=args.material))
        print(f'saved {out}', flush=True)
    except BaseException as exc:
        meta.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        if landing is not None and landing.samples:
            meta['landing_preflight'] = landing.summary()
        (out/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
        if records[0]:
            all_rows = []
            for e, slip in enumerate(args.slip):
                # repr is round-trip exact and avoids six-decimal directory collisions.
                lane_out = out/f'lambda_{slip!r}'
                write_csv(lane_out/'process.csv', records[e])
                lane_meta = dict(meta, slip_m=slip, row=e, recorded_samples=len(records[e]))
                (lane_out/'metadata.json').write_text(json.dumps(lane_meta, indent=2)+'\n')
                all_rows.extend(records[e])
            write_csv(out/'process.csv', all_rows)
        env.close()
    from receiver_plots import plot_simulation
    plot_simulation(out)


if __name__ == '__main__':
    run(parse_args())
