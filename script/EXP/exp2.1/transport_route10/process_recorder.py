"""Paired process diagnostics using the manuscript's snapshot21 transport protocol.

This backend changes only the material row source and installs read-only probes;
the five-visit evaluator, policy masks and outcome calculations remain those of
snapshot21. No Taichi initialization or simulation happens when importing it.
"""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _csv(path, records):
    if not records:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class ProcessRecorder:
    """Post-step process states; initial states are captured after row assignment."""

    def __init__(self, env, output, label, panel, control_dt, travel_steps,
                 num_waypoints, stride, plan, no_scenes=False,particle_stride=0):
        diagnostic = _load_module(
            "interaction_transport_particle_probe",
            Path(__file__).resolve().parent / "particle_probe.py",
        )
        self.env = env
        self.probe = diagnostic.ParticleProbe(env.unwrapped)
        self.output = Path(output) / label
        self.output.mkdir(parents=True, exist_ok=False)
        self.label, self.panel = label, panel
        self.dt, self.travel_steps = control_dt, travel_steps
        self.num_waypoints, self.stride, self.plan = num_waypoints, stride, plan
        self.records, self.states, self.snapshots = [], [], []
        self.initial_states = []
        self.previous = {}
        self.decision_records = []
        self.pending_observation = None
        self.policy_clock = np.zeros(env.unwrapped.num_envs)
        self.leg_started = {}
        self.initial_count = {}
        self.capture = None
        self.no_scenes = no_scenes
        self.particle_stride=particle_stride
        # SceneCapture exports actual simulator particles and mesh geometry.
        # Its Blender rendering is performed separately from physics collection.
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from shared import SceneCapture
        if not no_scenes:
            self.capture = SceneCapture(env, Path(output), task="transport", label=label)

    def initial(self, row_indices, lane_ids):
        import torch
        rows = np.full(self.env.unwrapped.num_envs, -1, dtype=np.int64)
        rows[lane_ids] = row_indices
        ckpt = self.env.unwrapped.agent.effectors[0].get_ckpt(device="cuda")
        targets = np.broadcast_to(self.plan["targets"][0], (len(rows), 3))
        u = self.env.unwrapped
        effector = u.agent.effectors[0]
        frame = u.taichi_env.simulator.readframe(env_ids=np.asarray(lane_ids, dtype=np.int32))
        selected_ckpt = effector.get_ckpt(env_ids=lane_ids, device="cuda")
        latest = effector.get_latest_pos().detach().cpu().numpy()
        for index, (row, lane) in enumerate(zip(row_indices, lane_ids)):
            fields = {key: selected_ckpt[key][index].detach().cpu().numpy().copy() for key in ("pos", "quat", "v", "w")}
            active = frame["used"][index] > 0
            for key in ("v", "C"):
                np.testing.assert_array_equal(frame[key][index][active], np.zeros_like(frame[key][index][active]))
            F = frame["F"][index][active]
            np.testing.assert_array_equal(F, np.broadcast_to(np.eye(3, dtype=F.dtype), F.shape))
            for key in ("v", "w"):
                np.testing.assert_array_equal(fields[key], np.zeros_like(fields[key]))
            np.testing.assert_array_equal(latest[lane], fields["pos"])
            self.initial_states.append(dict(row=int(row), source_row_id=int(self.panel["source_row_ids"][row]),
                x=frame["x"][index].copy(), used=frame["used"][index].copy(), bodypos=fields["pos"], quat=fields["quat"],
                cup_vel=fields["v"], omega=fields["w"], latest_pos=latest[lane].copy(),
                particle_v=frame["v"][index].copy(), particle_C=frame["C"][index].copy(), particle_F=frame["F"][index].copy()))
        self._capture(
            rows=rows, steps=np.zeros(len(rows), dtype=np.int32),
            waypoints=np.zeros(len(rows), dtype=np.int32),
            holding=np.zeros(len(rows), dtype=bool),
            hold_complete=np.zeros(len(rows), dtype=bool),
            actions=torch.zeros((len(rows), 6), device="cuda"),
            positions=ckpt["pos"].detach().cpu().numpy(), targets=targets,
        )

    def __call__(self, *, env, **kwargs):
        self._capture(**kwargs)

    def _capture(self, *, rows, steps, waypoints, holding, hold_complete,
                 actions, positions, targets):
        import torch
        u = self.env.unwrapped
        state = u.taichi_env.simulator.get_rl_state(device="cuda")
        x = state["x"].contiguous()
        v = state["v"]
        used = state["used"].to(torch.int32).contiguous()
        ckpt = u.agent.effectors[0].get_ckpt(env_ids=None, device="cuda")
        self.probe.bowl.set_positions(None, positions)
        geom = torch.full((*used.shape, 3), float("nan"), device=x.device)
        self.probe.geometry(x, used, geom)
        active = used > 0
        target = active & (geom[..., 0] <= 0)
        bowl = active & (geom[..., 1] <= 0)
        below = x[..., 1] < float(u.cfg.task.spill_height_threshold)
        counts = {
            "active_count": active.sum(1), "target_count": target.sum(1),
            "bowl_count": bowl.sum(1), "outside_bowl_count": (active & ~bowl).sum(1),
            "outside_target_in_bowl_count": (active & ~target & bowl).sum(1),
            "outside_target_outside_bowl_below_spill_count": (active & ~target & ~bowl & below).sum(1),
            "outside_target_outside_bowl_above_spill_count": (active & ~target & ~bowl & ~below).sum(1),
        }
        denom = active.sum(1).clamp(min=1)
        weight = active[..., None]
        centroid = (torch.where(weight, x, 0).sum(1) / denom[:, None])
        # Local velocity relative to translating/rotating bowl, not merely |v|.
        offset = x - ckpt["pos"][:, None, :]
        body_motion = ckpt["v"][:, None, :] + torch.linalg.cross(
            ckpt["w"][:, None, :].expand_as(offset), offset, dim=-1)
        relative_velocity = v - body_motion
        relative_mean = torch.where(weight, relative_velocity, 0).sum(1) / denom[:, None]
        relative_speed = torch.where(active, torch.linalg.vector_norm(relative_velocity, dim=-1), 0).sum(1) / denom
        variance = torch.where(weight, (x-centroid[:, None, :])**2, 0).sum(1) / denom[:, None]
        arrays = {key: value.detach().cpu().numpy() for key, value in counts.items()}
        body = {key: ckpt[key].detach().cpu().numpy() for key in ("pos", "quat", "v", "w")}
        extras = {"particle_centroid": centroid.cpu().numpy(),
                  "particle_position_variance": variance.cpu().numpy(),
                  "relative_velocity_mean": relative_mean.cpu().numpy(),
                  "relative_speed_mean": relative_speed.cpu().numpy()}
        raw_actions = actions.detach().cpu().numpy()
        clip = getattr(self.env, "clip_actions", None)
        requested_actions = np.clip(raw_actions, -clip, clip) if clip is not None else raw_actions.copy()
        # _last_actions_tensor is AFTER the environment's [-1,1] clamp and
        # boundary clipping. Raw network output is not the applied command.
        applied = (u._last_actions_tensor.detach().cpu().numpy().copy()
                   if u._last_actions_tensor is not None else np.zeros_like(raw_actions))
        scaled_commands = applied * np.asarray(u.cfg.actions.action_scale_v)[None, :]
        transport_state = getattr(u, "transport_state", None)
        rates = (transport_state.collection_rate.detach().cpu().numpy()
                 if transport_state is not None else None)
        for lane in np.flatnonzero(rows >= 0):
            row, step, waypoint = int(rows[lane]), int(steps[lane]), int(waypoints[lane])
            self.policy_clock[lane] = step*self.dt
            count = int(arrays["active_count"][lane])
            if step == 0:
                self.initial_count[row] = count
                self.leg_started[row] = (0, 0)
            initial_count = self.initial_count[row]
            old = self.previous.get(row)
            if old is not None and old["waypoint"] != waypoint:
                self.leg_started[row] = (waypoint, step - 1)
            leg_steps = step - self.leg_started[row][1]
            distance = float(np.linalg.norm(positions[lane, [0, 2]] - targets[lane, [0, 2]]))
            arrival = step > 0 and not holding[lane] and distance <= .03 + 1e-9
            final = bool(hold_complete[lane] and waypoint == self.num_waypoints - 1)
            timeout = step > 0 and not holding[lane] and not arrival and leg_steps >= self.travel_steps
            events = []
            if step == 0: events.append("initial")
            if step > 0 and step % self.stride == 0: events.append("periodic")
            if self.particle_stride and step>0 and step%self.particle_stride==0 and 'periodic' not in events:events.append('periodic')
            if arrival: events.append("waypoint_arrival")
            if hold_complete[lane]: events.append("observation_end")
            if final: events.append("final")
            if timeout: events.append("timeout")
            record = {
                "row": row, "source_row_id": int(self.panel["source_row_ids"][row]),
                "cohort": str(self.panel["cohort"][row]), "model": self.label,
                "step": step, "time_s": step*self.dt, "waypoint": waypoint,
                "holding": bool(holding[lane]), "hold_complete": bool(hold_complete[lane]),
                "phase": "initial" if step == 0 else ("observation" if holding[lane] or arrival else "travel"),
                "snapshot_event": "+".join(events), "initial_particle_count": initial_count,
                "collection_rate": float(rates[lane]) if step > 0 and rates is not None else float(arrays["target_count"][lane]/max(initial_count, 1)),
                **{key: int(value[lane]) for key, value in arrays.items()},
                "target_fraction": float(arrays["target_count"][lane]/max(initial_count, 1)),
                "bowl_fraction": float(arrays["bowl_count"][lane]/max(initial_count, 1)),
                "outside_bowl_fraction": float(arrays["outside_bowl_count"][lane]/max(initial_count, 1)),
                "relative_speed_mean": float(extras["relative_speed_mean"][lane]),
            }
            acceleration = np.zeros(3) if old is None else (body["v"][lane] - old["velocity"])/self.dt
            for j, axis in enumerate("xyz"):
                record[f"body_{axis}"] = float(body["pos"][lane, j])
                record[f"velocity_{axis}"] = float(body["v"][lane, j])
                record[f"acceleration_{axis}"] = float(acceleration[j])
                record[f"angular_velocity_{axis}"] = float(body["w"][lane, j])
                record[f"target_{axis}"] = float(targets[lane, j])
                record[f"particle_centroid_{axis}"] = float(extras["particle_centroid"][lane, j])
                record[f"relative_velocity_{axis}"] = float(extras["relative_velocity_mean"][lane, j])
            for j in range(6):
                record[f"action_raw_{j}"] = float(raw_actions[lane, j])
                record[f"action_{j}"] = float(applied[lane, j])
            self.records.append(record)
            self.states.append(dict(row=row, step=step, time_s=step*self.dt,
                waypoint=waypoint, holding=bool(holding[lane]),
                source_row_id=int(self.panel["source_row_ids"][row]),
                positions=body["pos"][lane].copy(), quaternions=body["quat"][lane].copy(),
                linear_velocities=body["v"][lane].copy(), angular_velocities=body["w"][lane].copy(),
                accelerations=acceleration.copy(), actions=applied[lane].copy(),
                raw_actions=raw_actions[lane].copy(), targets=np.array(targets[lane], copy=True),
                requested_actions=requested_actions[lane].copy(),
                scaled_commands=scaled_commands[lane].copy(),
                particle_centroid=extras["particle_centroid"][lane].copy(),
                relative_velocity_mean=extras["relative_velocity_mean"][lane].copy(),
                collection_rates=record["collection_rate"], bowl_fraction=record["bowl_fraction"],
                outside_bowl_fraction=record["outside_bowl_fraction"],
                relative_speed_mean=record["relative_speed_mean"]))
            if step > 0 and self.pending_observation is not None:
                self.decision_records.append(dict(row=row,step=step,
                    observation=self.pending_observation[lane].copy()))
            self.previous[row] = {"velocity": body["v"][lane].copy(), "waypoint": waypoint}
            if events and (not self.no_scenes or step == 0 or self.particle_stride):
                event = "+".join(events)
                self.snapshots.append(dict(row=row, source_row_id=int(self.panel["source_row_ids"][row]),
                    step=step, time_s=step*self.dt, waypoint=waypoint, event=event,
                    x=x[lane].cpu().numpy(), v=v[lane].cpu().numpy(),
                    used=used[lane].cpu().numpy(), bodypos=body["pos"][lane].copy(),
                    quat=body["quat"][lane].copy(), target=np.array(targets[lane], copy=True)))
                if self.capture is not None:
                    self.capture.capture(lane, row, step, step*self.dt, event)

    def save(self, traces):
        if self.capture is not None:
            self.capture.save()
        records = sorted(self.records, key=lambda r: (r["row"], r["step"]))
        for record in records:
            record["episode_valid"] = not bool(traces["invalid_episode"][record["row"]])
            record["stop_reason"] = str(traces["stop_reason"][record["row"]])
            if record["episode_valid"]:
                if record["active_count"] != record["initial_particle_count"]:
                    raise AssertionError(f"Particle count changed in valid row {record['row']} at step {record['step']}")
                partition = sum(record[key] for key in (
                    "target_count", "outside_target_in_bowl_count",
                    "outside_target_outside_bowl_below_spill_count",
                    "outside_target_outside_bowl_above_spill_count"))
                if partition != record["active_count"]:
                    raise AssertionError("Particle region partition does not conserve active count")
        _csv(self.output / "process.csv", records)
        if self.decision_records:
            np.savez_compressed(self.output / "decision_observations.npz",
                **{key:np.asarray([r[key] for r in self.decision_records])
                   for key in self.decision_records[0]},
                timing="Observation supplied to policy immediately before the recorded poststep state. step is poststep index.")
        states = sorted(self.states, key=lambda r: (r["row"], r["step"]))
        sizes = np.bincount([r["row"] for r in states], minlength=len(self.panel["parameters"]))
        np.savez_compressed(self.output / "trajectories.npz",
            **{key: np.asarray([r[key] for r in states]) for key in states[0]},
            episode_offsets=np.concatenate(([0], np.cumsum(sizes))),
            parameters=self.panel["parameters"], source_row_ids=self.panel["source_row_ids"],
            cohort=self.panel["cohort"], control_dt=self.dt,
            invalid_episode=traces["invalid_episode"], stop_reason=traces["stop_reason"])
        if self.snapshots:
            snapshots = sorted(self.snapshots, key=lambda r: (r["row"], r["step"]))
            np.savez_compressed(self.output / "snapshots.npz",
                **{key: np.stack([r[key] for r in snapshots]) for key in snapshots[0]})
            initial = sorted(self.initial_states, key=lambda record: record["row"])
            if len(initial) != len(self.panel["parameters"]):
                raise AssertionError("Incomplete initial-state archive")
            initial_arrays = {key: np.stack([record[key] for record in initial]) for key in initial[0]}
            np.savez_compressed(self.output / "initial_states.npz", **initial_arrays)
            if self.label == "blind_all":
                reference = self.output.parent / "oracle" / "initial_states.npz"
                with np.load(reference, allow_pickle=False) as data:
                    for key, values in initial_arrays.items():
                        if not np.array_equal(values, data[key]):
                            raise AssertionError(f"M0/M6 initial state mismatch: {key}")
                (self.output.parent / "initial_state_pairing.json").write_text(json.dumps(dict(
                    status="passed", comparison="bitwise identical per row", rows=len(initial),
                    checked_arrays=list(initial_arrays)))+"\n")
        summary = []
        for row in range(len(self.panel["parameters"])):
            steps = sizes[row]-1
            summary.append(dict(row=row, source_row_id=int(self.panel["source_row_ids"][row]),
                cohort=str(self.panel["cohort"][row]), model=self.label,
                final_quality_pct=float(traces["waypoint_collection_mean"][row, -1])*100,
                length=int(steps), execution_time_s=float(steps*self.dt),
                completed_waypoints=int(traces["completed_waypoints"][row]),
                stop_reason=str(traces["stop_reason"][row]),
                valid=not bool(traces["invalid_episode"][row])))
        _csv(self.output / "episodes.csv", summary)


def run(args):
    """Run the two approved checkpoints; ``output_dir`` is the task directory."""
    with np.load(Path(args.panel), allow_pickle=False) as data:
        panel = {key: np.array(data[key], copy=True) for key in ("parameters", "source_row_ids", "cohort")}
    if args.limit is not None:
        panel = {key: value[:args.limit] for key, value in panel.items()}
    parameters = panel["parameters"]
    if parameters.ndim != 2 or parameters.shape[1] != 5 or len(parameters) == 0 or not np.isfinite(parameters).all():
        raise ValueError("panel must contain a nonempty finite N x 5 parameter array")
    if any(len(value) != len(parameters) for value in panel.values()):
        raise ValueError("panel row arrays have different lengths")
    if args.snapshot_stride < 1 or args.num_envs < 1:
        raise ValueError("snapshot stride and lane count must be positive")
    from shared import resolve_models, sha256
    models = resolve_models("transport", getattr(args,"model_manifest",None))
    M0, M6 = models["oracle"], models["blind_all"]
    checkpoint_hashes = {str(path): sha256(path) for path in (M0, M6)}
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    base = _load_module("interaction_transport_snapshot21",
        ROOT / "script/EXP/exp2.1/transport/snapshot21/collect_data.py")
    original_hash = base._checkpoint_sha256
    def checkpoint_hash(path):
        key = str(path)
        return checkpoint_hashes[key] if key in checkpoint_hashes else original_hash(path)
    # Fingerprints recorded before loading remain valid if an external process
    # reorganizes checkpoint folders while policies are resident in memory.
    base._checkpoint_sha256 = checkpoint_hash
    # Fixed material rows with the original fixed initial position. The base's
    # --material-panel path introduces random x jitter and is intentionally unused.
    base.ROWS_PER_SALTELLI_GROUP = 1
    def fixed_rows(*, base_sample_count, seed, parameter_config):
        if base_sample_count != len(parameters):
            raise ValueError("unexpected material row count")
        for index, name in enumerate(base.PARAMETER_NAMES):
            lower, upper = parameter_config[name]["range"]
            if np.any((parameters[:, index] < lower) | (parameters[:, index] > upper)):
                raise ValueError(f"panel {name} values outside checkpoint normalization domain")
        return parameters.copy()
    base.generate_sobol_samples = fixed_rows
    original_evaluate = base.evaluate_waypoint_parameter_rows
    original_set_state = base._set_batch_state
    original_write = base._write_model_outputs
    def evaluate(**kwargs):
        recorder = ProcessRecorder(kwargs["env"], output, kwargs["description"], panel,
            kwargs["control_dt"], kwargs["travel_steps"], len(kwargs["plan"]["targets"]),
            args.snapshot_stride, kwargs["plan"], no_scenes=getattr(args,'no_scenes',False),particle_stride=getattr(args,'particle_stride',0))
        coordinate=getattr(args,'descriptor_coordinate',None)
        if getattr(args,"record_observations",False) or coordinate:
            original_policy=kwargs['policy']
            def observed_policy(observations):
                if coordinate and recorder.label=='oracle':
                    import torch
                    observations=observations.clone()
                    value=observations['policy'] if hasattr(observations,'keys') else observations
                    begin,end=args.descriptor_window
                    mask=torch.as_tensor((recorder.policy_clock>=begin)&(recorder.policy_clock<end),device=value.device)
                    index=['rho','K','yield_stress','flow_index','slip_length'].index(coordinate)
                    value[mask,-5+index]=args.descriptor_normalized_value
                value=observations['policy'] if hasattr(observations,'keys') else observations
                if getattr(args,'record_observations',False):
                    recorder.pending_observation=value.detach().cpu().numpy().copy()
                if recorder.label=='blind_all' and recorder.pending_observation is not None:
                    # The base policy wrapper applies this exact five-column
                    # mask before inference; store its effective actor input.
                    recorder.pending_observation[:,-5:]=0
                return original_policy(observations)
            kwargs['policy']=observed_policy
        def assign_state(env, **state_kwargs):
            original_set_state(env, **state_kwargs)
            lane_ids = state_kwargs.get("lane_ids")
            if lane_ids is None:
                lane_ids = np.arange(len(state_kwargs["row_indices"]))
            effector = env.unwrapped.agent.effectors[0]
            ckpt = effector.get_ckpt(env_ids=lane_ids, device="cuda")
            ckpt["v"].zero_()
            ckpt["w"].zero_()
            effector.set_ckpt(ckpt, env_ids=lane_ids)
            effector.update_latest_pos(env_ids=lane_ids)
            env.unwrapped._cached_rl_state = None
            base.set_waypoint_geometry(env, lane_ids, kwargs["plan"], np.zeros(len(lane_ids), dtype=np.int32))
            recorder.initial(state_kwargs["row_indices"], lane_ids)
        base._set_batch_state = assign_state
        try:
            traces = original_evaluate(**kwargs, step_observer=recorder)
            recorder.save(traces)
            return traces
        finally:
            base._set_batch_state = original_set_state
    base.evaluate_waypoint_parameter_rows = evaluate
    def write_outputs(**kwargs):
        metadata = dict(kwargs["model_metadata"])
        metadata.update(sampling_design="fixed_source_material_panel_complete_initial_state_v2",
            initialization_correction="Explicit zero cup v/w and synchronized latest_pos on fresh lane; particle v=0/C=0/F=identity asserted and archived.",
            source_row_ids=panel["source_row_ids"].tolist(), cohort=panel["cohort"].tolist(),
            material_panel=str(Path(args.panel).resolve()), trajectory_diagnostics="../"+kwargs["model_name"],
            diagnostic_capture="read-only post-step before target changes or evaluator lane resets",
            diagnostic_invalid_episode_rule="Exclude all particle/body diagnostics for invalid episodes; unexpected env dones can auto-reset before observer.")
        metadata["active_action_channels"] = [0, 1, 2]
        metadata["action_channels"] = ["vx", "vy", "vz", "wx", "wy", "wz"]
        metadata["action_scale_v"] = list(kwargs["model_metadata"].get("action_scale_v", (1., 1., 1., 0., 0., 0.)))
        metadata['descriptor_intervention']=dict(coordinate=getattr(args,'descriptor_coordinate',None) if kwargs['model_name']=='oracle' else None,
            normalized_value=getattr(args,'descriptor_normalized_value',None),window_s=getattr(args,'descriptor_window',None),
            actual_physics='Fixed supplied material coordinates; optional intervention changes only M0 actor input before inference.')
        kwargs["model_metadata"] = metadata
        original_write(**kwargs)
        path = Path(kwargs["output_dir"]) / (kwargs["model_name"]+"_results.npz")
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        values.update(source_row_ids=panel["source_row_ids"], cohort=panel["cohort"])
        np.savez_compressed(path, **values)
    base._write_model_outputs = write_outputs
    argv = ["--oracle", str(M0), "--blind_all", str(M6),
        "--num_samples", str(len(parameters)), "--num_envs", str(min(args.num_envs, len(parameters))),
        "--mpm-grid-size", "64", "--physics_mode", "regularized_flip",
        "--seed", str(getattr(args, "seed", 42)), "--headless", "--output_dir", str(output/"evaluation")]
    metadata = dict(task="transport", protocol="snapshot21", checkpoints=[str(M0), str(M6)],
        checkpoint_sha256=[base._checkpoint_sha256(path) for path in (M0, M6)],
        invocation=sys.argv, collector_args=argv, parameter_names=list(base.PARAMETER_NAMES),
        source_row_ids=panel["source_row_ids"].tolist(), cohort=panel["cohort"].tolist(),
        paired_initial_state="Fixed original bowl and particle initialization; zero effector v/w and sync latest_pos on every assignment; no x jitter",
        control_dt_s=.1, num_waypoints=5, observation_seconds=2.,
        particle_snapshot_stride=getattr(args,'particle_stride',0),
        particle_proxy_caveat="Near-wall occupancy, relative velocity and outside-target counts do not alone establish adhesion or physical spillage.",
        initial_action_rule="step 0 actions are zero placeholders and must be excluded from action statistics")
    (output/"backend_metadata.json").write_text(json.dumps(metadata, indent=2)+"\n")
    return base.run_collection(base.parse_args(argv))
