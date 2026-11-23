"""Provenance and real-state screenshot capture for matched interaction runs."""
from pathlib import Path
import hashlib
import json

def _find(root, tail):
    """Files under root ending in tail (a relative path); follows symbolic links, unlike Path.glob."""
    import os
    tail = Path(tail).parts
    return sorted(Path(d) / tail[-1] for d, _, files in os.walk(root, followlinks=True)
                  if tail[-1] in files and Path(d).parts[-(len(tail) - 1):] == tail[:-1])


ROOT = Path(__file__).resolve().parents[4]
MODELS = {
    'pouring': {
        'oracle': ROOT / 'logs/rsl_rl/exp9.18-pouring-M0-seed42/2026-09-18_16-21-58/model_600.pt',
        'blind_all': ROOT / 'logs/rsl_rl/exp9.18-pouring-M6-seed42/2026-09-18_16-22-17/model_600.pt',
    },
    'transport': {
        'oracle': ROOT / 'logs/rsl_rl/exp9.6-transport-M0-seed43/2026-09-14_22-02-02/model_500.pt',
        'blind_all': ROOT / 'logs/rsl_rl/exp9.6-transport-M6-seed43/2026-09-14_22-02-01/model_500.pt',
    },
}
EXPECTED_HASHES = {
    'pouring': {'oracle':'027f41760e0cd044e1b33494ad4b01740bb75b78dfa32a1f3e7b4b2b388f4111',
                'blind_all':'70dd3a5a91c846f8b6c6400499561d869a13dcaab54c49d41d64f18c5b8fffbc'},
    'transport': {'oracle':'6eeb8b968dc12bd67849c137345ab84f0920f090a13cb032bb349bb87cd8c2d9',
                  'blind_all':'26cca9b91887463570264256dcd51c4fe3ec833c9ee93e0062645c4ecc806393'},
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_models(task, manifest=None):
    """Resolve a reorganized experiment folder, never substitute another model."""
    if manifest is not None:
        declared = json.loads(Path(manifest).read_text())[task]
        models = {}
        for label in ('oracle', 'blind_all'):
            item = declared[label]
            path = Path(item['path'])
            if not path.is_absolute(): path = ROOT / path
            if not path.is_file():
                # 模型已移到 logs/rsl_rl/paper/...：按 <exp>/<run>/<file> 查找，哈希仍需一致
                hits = [p for p in _find(ROOT/'logs/rsl_rl', Path(*path.parts[-3:])) if sha256(p) == item['sha256']]
                if len(hits) == 1: path = hits[0]
            if not path.is_file() or sha256(path) != item['sha256']:
                raise ValueError(f'Manifest checkpoint missing or fingerprint differs: {path}')
            models[label] = path
        return models
    models={}
    for label,original in MODELS[task].items():
        relative=original.relative_to(ROOT/'logs/rsl_rl')
        candidates=[original] if original.is_file() else _find(ROOT/'logs/rsl_rl', relative)
        matches=[p for p in candidates if sha256(p)==EXPECTED_HASHES[task][label]]
        if len(matches)!=1:raise FileNotFoundError(f'Expected {task}/{label} checkpoint {original} with SHA {EXPECTED_HASHES[task][label]}; found {len(matches)} exact matches.')
        models[label]=matches[0]
    return models


class NoSceneCapture:
    """Keep trajectory-only runs separate from particle/mesh scene exports."""
    def __init__(self, env, out, task, label):
        self.out = Path(out) / label
        self.out.mkdir(parents=True, exist_ok=False)
    def capture(self, *args, **kwargs):
        pass
    def save(self):
        pass


class SceneCapture:
    """Export actual simulation particles/meshes; never alter simulator state."""
    def __init__(self, env, out, task, label):
        from rheo.renderers.blender_offline_renderer import BlenderOfflineRenderer, BlenderRenderConfig
        self.env = env.unwrapped
        self.out = Path(out) / label / 'scenes'
        camera = ((1.15, .9, 1.4), (.5, .32, .5)) if task == 'pouring' else ((2.15, 1.45, 2.25), (1., .17, .5))
        self.config = BlenderRenderConfig(
            output_dir=str(self.out), auto_camera=False,
            camera_pos=camera[0], camera_lookat=camera[1], camera_lens=48.,
            resolution=(1280, 720), engine='BLENDER_EEVEE', samples=64,
            fluid_grid_spacing=.004, fluid_radius_scale=1.6,
            background=(.92, .94, .96),
        )
        self.renderer = BlenderOfflineRenderer(self.config)
        self.renderer.build(self.env.taichi_env.simulator, self.env.taichi_env.particles)
        self.frames = []; self.seen = {}; self.task = task; self.label = label

    def capture(self, lane, row, step, time_s, event):
        key = (int(row), int(step))
        if key in self.seen:
            entry = self.frames[self.seen[key]]
            if event not in entry['events']:
                entry['events'].append(event)
            return
        frame = len(self.frames)
        # Headless simulation need not refresh visual vertices every step.
        # Update only the visual mesh from the unchanged current effector pose.
        for effector in self.env.agent.effectors:
            mesh = getattr(effector, 'mesh', None)
            if mesh is not None and hasattr(mesh, 'update_vertices'):
                mesh.update_vertices(env_ids=int(lane))
        snapshot, manifest = self.renderer.capture_frame(frame, env_id=int(lane))
        entry = dict(frame=frame, row=int(row), step=int(step), time_s=float(time_s),
                     task=self.task, model=self.label, events=[event],
                     snapshot=str(snapshot), manifest=str(manifest),visual_mesh_pose_synchronized=True)
        self.seen[key] = frame
        self.frames.append(entry)

    def save(self):
        from dataclasses import asdict
        (self.out / 'index.json').write_text(json.dumps(dict(
            config=asdict(self.config), frames=self.frames,
            note='Actual simulator state. Surface reconstruction is a visual aid; raw particles are preserved. Fixed camera across models and frames.'
        ), indent=2) + '\n')
