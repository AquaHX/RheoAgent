# Copyright (c) 2024-2025, RheoAgent Project
# All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Renderer-side kinematic robot overlay."""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import yaml

from .ur_kinematics import UR7eKinematics, pose_from_pos_quat, pose_from_xyz_rpy


LINK_VISUALS = (
    ("base_link_inertia", "base"),
    ("shoulder_link", "shoulder"),
    ("upper_arm_link", "upper_arm"),
    ("forearm_link", "forearm"),
    ("wrist_1_link", "wrist_1"),
    ("wrist_2_link", "wrist_2"),
    ("wrist_3_link", "wrist_3"),
)


@dataclass
class OverlayMesh:
    link_name: str
    vertices: np.ndarray
    normals: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    visual_origin: np.ndarray

    @property
    def n_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def n_faces(self) -> int:
        return int(self.faces.shape[0])


@dataclass
class _MeshVisual:
    face_colors: Optional[np.ndarray] = None
    vertex_colors: Optional[np.ndarray] = None


@dataclass
class _LoadedMesh:
    vertices: np.ndarray
    faces: np.ndarray
    vertex_normals: np.ndarray
    visual: _MeshVisual


# 仓库内置的 UR description 位置（source/rheo_asset/robots/ur_description）
DEFAULT_UR_DESCRIPTION_ROOT = (
    Path(__file__).resolve().parents[2] / "rheo_asset" / "robots" / "ur_description"
)
UR_DESCRIPTION_ROOT_ENV = "UR_DESCRIPTION_ROOT"


def resolve_ur_description_root(description_root: Optional[str] = None) -> Path:
    """Resolve the UR description root without machine-specific absolute paths.

    Priority: explicit ``description_root`` -> ``$UR_DESCRIPTION_ROOT`` ->
    the bundled ``source/rheo_asset/robots/ur_description``.
    """
    candidates = []
    if description_root:
        candidates.append(Path(description_root).expanduser())
    env_root = os.environ.get(UR_DESCRIPTION_ROOT_ENV)
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(DEFAULT_UR_DESCRIPTION_ROOT)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        "UR description root not found. Set robot_visualization.ur_description_root "
        f"or ${UR_DESCRIPTION_ROOT_ENV}. Tried:\n  {tried}"
    )


class _URDescriptionLoader(yaml.SafeLoader):
    """SafeLoader that also accepts the ``!degrees`` tag of newer UR descriptions."""


_URDescriptionLoader.add_constructor(
    "!degrees",
    lambda loader, node: float(np.deg2rad(float(loader.construct_scalar(node)))),
)


def _load_yaml(path: Path) -> Mapping:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.load(stream, Loader=_URDescriptionLoader)


def _resolve_package_path(description_root: Path, filename: str) -> Path:
    if filename.startswith("package://"):
        parts = filename[len("package://") :].split("/", 1)
        if len(parts) != 2:
            raise ValueError(f"Unsupported package mesh URI: {filename}")
        return description_root / parts[1]
    if filename.startswith("file://"):
        return Path(filename[len("file://") :])
    return Path(filename)


def _mesh_uri(visual_params: Mapping, mesh_key: str, preferred_kind: str) -> str:
    mesh_files = visual_params["mesh_files"][mesh_key]
    section = mesh_files.get(preferred_kind) or mesh_files.get("visual")
    mesh = section["mesh"]
    return f"package://{mesh['package']}/{mesh['path']}"


def _as_mesh(loaded):
    import trimesh

    if isinstance(loaded, trimesh.Scene):
        geometries = [geom for geom in loaded.geometry.values()]
        if not geometries:
            raise ValueError("mesh scene contains no geometry")
        return trimesh.util.concatenate(geometries)
    return loaded


def _normalize_rgba(colors, n_vertices: int) -> Optional[np.ndarray]:
    if colors is None:
        return None
    colors = np.asarray(colors, dtype=np.float32)
    if colors.size == 0:
        return None
    if colors.ndim == 1:
        colors = np.tile(colors.reshape(1, -1), (n_vertices, 1))
    if colors.shape[0] != n_vertices:
        if colors.shape[0] == 1:
            colors = np.tile(colors, (n_vertices, 1))
        else:
            return None
    if colors.shape[1] == 3:
        alpha = np.ones((n_vertices, 1), dtype=np.float32)
        colors = np.concatenate([colors, alpha], axis=1)
    if colors.shape[1] < 4:
        return None
    if colors.max(initial=0.0) > 1.0:
        colors = colors / 255.0
    return colors[:, :4].astype(np.float32)


def _colors_are_visible(colors: np.ndarray) -> bool:
    return float(np.mean(colors[:, :3])) >= 0.05 and float(np.mean(colors[:, 3])) >= 0.05


def _alpha_is_visible(colors: np.ndarray) -> bool:
    return float(np.mean(colors[:, 3])) >= 0.05


def _face_colors_to_vertex_colors(mesh, face_colors, n_vertices: int) -> Optional[np.ndarray]:
    if face_colors is None:
        return None
    face_colors = np.asarray(face_colors, dtype=np.float32)
    faces = np.asarray(getattr(mesh, "faces", []), dtype=np.int64)
    if face_colors.ndim != 2 or faces.ndim != 2 or len(face_colors) != len(faces):
        return None
    if face_colors.shape[1] == 3:
        alpha = np.ones((len(face_colors), 1), dtype=np.float32)
        face_colors = np.concatenate([face_colors, alpha], axis=1)
    if face_colors.shape[1] < 4:
        return None
    if face_colors.max(initial=0.0) > 1.0:
        face_colors = face_colors / 255.0

    vertex_colors = np.zeros((n_vertices, 4), dtype=np.float32)
    counts = np.zeros((n_vertices, 1), dtype=np.float32)
    for face, face_color in zip(faces, face_colors[:, :4]):
        valid = face[(face >= 0) & (face < n_vertices)]
        vertex_colors[valid] += face_color
        counts[valid] += 1.0
    mask = counts[:, 0] > 0.0
    if not np.any(mask):
        return None
    vertex_colors[mask] /= counts[mask]
    vertex_colors[~mask] = np.mean(face_colors[:, :4], axis=0)
    return vertex_colors


def _visual_colors(mesh, visual, n_vertices: int) -> Optional[np.ndarray]:
    colors = _normalize_rgba(getattr(visual, "vertex_colors", None), n_vertices)
    if colors is not None and _colors_are_visible(colors):
        return colors

    colors = _face_colors_to_vertex_colors(
        mesh, getattr(visual, "face_colors", None), n_vertices
    )
    if colors is not None and _colors_are_visible(colors):
        return colors
    return None


def _xml_tag(name: str) -> str:
    return name.rsplit("}", 1)[-1]


def _parse_color_text(text: Optional[str]) -> Optional[np.ndarray]:
    if text is None:
        return None
    values = [float(v) for v in text.split()]
    if len(values) < 3:
        return None
    if len(values) == 3:
        values.append(1.0)
    return np.asarray(values[:4], dtype=np.float32)


def _parse_float_array(source) -> Tuple[np.ndarray, int]:
    array_node = None
    stride = 3
    for child in source.iter():
        tag = _xml_tag(child.tag)
        if tag == "float_array":
            array_node = child
        elif tag == "accessor" and "stride" in child.attrib:
            stride = int(child.attrib["stride"])
    if array_node is None or array_node.text is None:
        return np.zeros((0, stride), dtype=np.float64), stride
    values = np.fromstring(array_node.text, sep=" ", dtype=np.float64)
    if values.size == 0:
        return np.zeros((0, stride), dtype=np.float64), stride
    return values.reshape((-1, stride)), stride


def _node_matrix(node) -> np.ndarray:
    for child in node:
        if _xml_tag(child.tag) == "matrix" and child.text:
            values = np.fromstring(child.text, sep=" ", dtype=np.float64)
            if values.size == 16:
                return values.reshape((4, 4))
    return np.eye(4, dtype=np.float64)


def _dae_material_colors(path: Path) -> Dict[str, np.ndarray]:
    try:
        root = ET.parse(path).getroot()
    except Exception:
        return {}

    effect_colors = {}
    for effect in root.iter():
        if _xml_tag(effect.tag) != "effect":
            continue
        effect_id = effect.attrib.get("id")
        if not effect_id:
            continue
        color = None
        for node in effect.iter():
            if _xml_tag(node.tag) == "diffuse":
                for child in node.iter():
                    if _xml_tag(child.tag) == "color":
                        color = _parse_color_text(child.text)
                        break
            if color is not None:
                break
        if color is not None:
            effect_colors[effect_id] = color

    material_colors = {}
    for material in root.iter():
        if _xml_tag(material.tag) != "material":
            continue
        material_id = material.attrib.get("id")
        if not material_id:
            continue
        for child in material.iter():
            if _xml_tag(child.tag) == "instance_effect":
                effect_id = child.attrib.get("url", "").lstrip("#")
                color = effect_colors.get(effect_id)
                if color is not None:
                    material_colors[material_id] = color
                    name = material.attrib.get("name")
                    if name:
                        material_colors[name] = color
                break
    return material_colors


def _geometry_node(root, geometry_id: str):
    for node in root.iter():
        if _xml_tag(node.tag) == "geometry" and node.attrib.get("id") == geometry_id:
            return node
    return None


def _dae_geometry_instances(root) -> List[Tuple[str, np.ndarray]]:
    instances = []
    for node in root.iter():
        if _xml_tag(node.tag) != "node":
            continue
        transform = _node_matrix(node)
        for child in node:
            if _xml_tag(child.tag) == "instance_geometry":
                geometry_id = child.attrib.get("url", "").lstrip("#")
                if geometry_id:
                    instances.append((geometry_id, transform))
    return instances


def _dae_vertices_sources(mesh_node) -> Dict[str, str]:
    vertices_sources = {}
    for vertices in mesh_node:
        if _xml_tag(vertices.tag) != "vertices":
            continue
        vertices_id = vertices.attrib.get("id")
        if not vertices_id:
            continue
        for child in vertices:
            if (
                _xml_tag(child.tag) == "input"
                and child.attrib.get("semantic") == "POSITION"
            ):
                vertices_sources[vertices_id] = child.attrib["source"].lstrip("#")
                break
    return vertices_sources


def _primitive_inputs(primitive, vertices_sources: Mapping[str, str]) -> Tuple[Dict[str, int], Dict[str, str], int]:
    offsets = {}
    sources = {}
    max_offset = 0
    for child in primitive:
        if _xml_tag(child.tag) != "input":
            continue
        semantic = child.attrib.get("semantic")
        offset = int(child.attrib.get("offset", "0"))
        source = child.attrib.get("source", "").lstrip("#")
        if semantic == "VERTEX":
            semantic = "POSITION"
            source = vertices_sources.get(source, source)
        if semantic in ("POSITION", "NORMAL"):
            offsets[semantic] = offset
            sources[semantic] = source
        max_offset = max(max_offset, offset)
    return offsets, sources, max_offset + 1


def _primitive_vcounts(primitive) -> List[int]:
    if _xml_tag(primitive.tag) == "triangles":
        return [3] * int(primitive.attrib.get("count", "0"))
    for child in primitive:
        if _xml_tag(child.tag) == "vcount" and child.text:
            return [int(v) for v in child.text.split()]
    return [3] * int(primitive.attrib.get("count", "0"))


def _primitive_indices(primitive) -> np.ndarray:
    for child in primitive:
        if _xml_tag(child.tag) == "p" and child.text:
            return np.fromstring(child.text, sep=" ", dtype=np.int64)
    return np.zeros((0,), dtype=np.int64)


def _transform_normal(normal: np.ndarray, transform: np.ndarray) -> np.ndarray:
    rot = transform[:3, :3]
    try:
        transformed = np.linalg.inv(rot).T @ normal
    except np.linalg.LinAlgError:
        transformed = rot @ normal
    norm = float(np.linalg.norm(transformed))
    if norm > 1e-12:
        transformed = transformed / norm
    return transformed


def _load_dae_mesh(path: Path):
    root = ET.parse(path).getroot()
    material_colors = _dae_material_colors(path)

    vertices_out = []
    normals_out = []
    faces_out = []
    face_colors = []

    instances = _dae_geometry_instances(root)
    if not instances:
        geometry_ids = [
            node.attrib["id"]
            for node in root.iter()
            if _xml_tag(node.tag) == "geometry" and "id" in node.attrib
        ]
        instances = [(geometry_id, np.eye(4, dtype=np.float64)) for geometry_id in geometry_ids]

    for geometry_id, transform in instances:
        geometry = _geometry_node(root, geometry_id)
        if geometry is None:
            continue
        mesh_node = next(
            (child for child in geometry if _xml_tag(child.tag) == "mesh"),
            None,
        )
        if mesh_node is None:
            continue

        source_arrays = {}
        for source in mesh_node:
            if _xml_tag(source.tag) == "source" and "id" in source.attrib:
                source_arrays[source.attrib["id"]] = _parse_float_array(source)[0]
        vertices_sources = _dae_vertices_sources(mesh_node)

        for primitive in mesh_node:
            if _xml_tag(primitive.tag) not in ("triangles", "polylist"):
                continue
            offsets, sources, stride = _primitive_inputs(primitive, vertices_sources)
            if "POSITION" not in offsets or "POSITION" not in sources:
                continue
            positions = source_arrays.get(sources["POSITION"])
            normals = source_arrays.get(sources.get("NORMAL", ""))
            if positions is None:
                continue

            p = _primitive_indices(primitive)
            vcounts = _primitive_vcounts(primitive)
            cursor = 0
            color = material_colors.get(
                primitive.attrib.get("material", ""),
                np.asarray([0.73, 0.76, 0.78, 1.0], dtype=np.float32),
            )
            for vcount in vcounts:
                polygon = []
                for _ in range(vcount):
                    corner = p[cursor : cursor + stride]
                    cursor += stride
                    pos_idx = int(corner[offsets["POSITION"]])
                    pos = positions[pos_idx, :3]
                    pos_h = np.append(pos, 1.0)
                    world_pos = (transform @ pos_h)[:3]
                    if normals is not None and "NORMAL" in offsets:
                        normal_idx = int(corner[offsets["NORMAL"]])
                        normal = normals[normal_idx, :3]
                        world_normal = _transform_normal(normal, transform)
                    else:
                        world_normal = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
                    vertex_index = len(vertices_out)
                    vertices_out.append(world_pos)
                    normals_out.append(world_normal)
                    polygon.append(vertex_index)

                for i in range(1, len(polygon) - 1):
                    faces_out.append([polygon[0], polygon[i], polygon[i + 1]])
                    face_colors.append(color)

    if not vertices_out or not faces_out:
        raise ValueError(f"DAE mesh contains no triangle geometry: {path}")

    return _LoadedMesh(
        vertices=np.asarray(vertices_out, dtype=np.float32),
        faces=np.asarray(faces_out, dtype=np.int32),
        vertex_normals=np.asarray(normals_out, dtype=np.float32),
        visual=_MeshVisual(face_colors=np.asarray(face_colors, dtype=np.float32)),
    )


def _dae_face_colors(path: Path, mesh) -> Optional[np.ndarray]:
    material_colors = _dae_material_colors(path)
    if not material_colors:
        return None

    try:
        root = ET.parse(path).getroot()
    except Exception:
        return None

    face_colors = []
    for node in root.iter():
        tag = _xml_tag(node.tag)
        if tag not in ("triangles", "polylist"):
            continue
        material = node.attrib.get("material")
        color = material_colors.get(material)
        if color is None:
            continue
        try:
            count = int(node.attrib.get("count", "0"))
        except ValueError:
            count = 0
        face_colors.extend([color] * count)

    if len(face_colors) != len(getattr(mesh, "faces", [])):
        return None
    return np.asarray(face_colors, dtype=np.float32)


def _dae_vertex_colors(
    mesh, mesh_path: Optional[Path], n_vertices: int
) -> Optional[np.ndarray]:
    if mesh_path is None or mesh_path.suffix.lower() != ".dae":
        return None
    colors = _face_colors_to_vertex_colors(
        mesh, _dae_face_colors(mesh_path, mesh), n_vertices
    )
    if colors is not None and _alpha_is_visible(colors):
        return colors
    return None


def _mesh_material_colors(
    mesh, n_vertices: int, mesh_path: Optional[Path] = None
) -> Optional[np.ndarray]:
    colors = _dae_vertex_colors(mesh, mesh_path, n_vertices)
    if colors is not None:
        return colors

    visual = getattr(mesh, "visual", None)
    if visual is None:
        return None

    if hasattr(visual, "to_color"):
        try:
            color_visual = visual.to_color()
        except Exception:
            color_visual = None
        if color_visual is not None:
            colors = _visual_colors(mesh, color_visual, n_vertices)
            if colors is not None:
                return colors

    colors = _visual_colors(mesh, visual, n_vertices)
    if colors is not None:
        return colors

    material = getattr(visual, "material", None)
    if material is None:
        return None
    for attr in ("main_color", "diffuse", "baseColorFactor", "ambient"):
        colors = _normalize_rgba(getattr(material, attr, None), n_vertices)
        if colors is not None and _colors_are_visible(colors):
            return colors
    return None


def _compensate_renderer_gamma(colors: np.ndarray, gamma: float) -> np.ndarray:
    if gamma <= 0.0 or abs(gamma - 1.0) < 1e-6:
        return colors.astype(np.float32)
    compensated = colors.astype(np.float32).copy()
    compensated[:, :3] = np.power(
        np.clip(compensated[:, :3], 0.0, 1.0), 1.0 / gamma
    )
    return compensated


def _vertex_colors(
    mesh,
    color: Tuple[float, float, float, float],
    use_mesh_colors: bool = True,
    mesh_path: Optional[Path] = None,
    renderer_color_gamma: float = 1.0,
) -> np.ndarray:
    n_vertices = len(mesh.vertices)
    rgba = np.asarray(color, dtype=np.float32)
    if not use_mesh_colors:
        colors = np.tile(rgba, (n_vertices, 1)).astype(np.float32)
        return _compensate_renderer_gamma(colors, renderer_color_gamma)

    colors = _mesh_material_colors(mesh, n_vertices, mesh_path)
    if colors is not None:
        return _compensate_renderer_gamma(colors, renderer_color_gamma)
    colors = np.tile(rgba, (n_vertices, 1)).astype(np.float32)
    return _compensate_renderer_gamma(colors, renderer_color_gamma)


class KinematicRobotOverlay:
    """Owns UR7e IK/FK state and visual meshes for GLRenderer."""

    def __init__(
        self,
        *,
        description_root: Optional[str] = None,
        ur_type: str = "ur7e",
        base_pos=(0.0, 0.0, 0.0),
        base_rpy=(-np.pi / 2.0, 0.0, 0.0),
        length_scale: float = 1.0,
        tool0_to_target_pos=(0.0, 0.0, 0.0),
        tool0_to_target_rpy=(0.0, 0.0, 0.0),
        mesh_kind: str = "visual",
        color=(0.73, 0.76, 0.78, 1.0),
        use_mesh_colors: bool = True,
        renderer_color_gamma: float = 3.5,
    ):
        self.description_root = resolve_ur_description_root(description_root)
        self.length_scale = float(length_scale)

        self.kinematics = UR7eKinematics(
            str(self.description_root),
            ur_type=ur_type,
            base_pos=base_pos,
            base_rpy=base_rpy,
            length_scale=self.length_scale,
        )
        self.ur_type = ur_type
        self.mesh_kind = mesh_kind
        self.color = color
        self.use_mesh_colors = bool(use_mesh_colors)
        self.renderer_color_gamma = float(renderer_color_gamma)
        self.tool0_to_target = pose_from_xyz_rpy(tool0_to_target_pos, tool0_to_target_rpy)
        self.meshes = self._load_meshes()
        self.last_solution = None
        self._warn_countdown = 0

    def _visual_origin(self, mesh_key: str, physical_params: Mapping, visual_params: Mapping) -> np.ndarray:
        # 新版 ur_description (>=2.2/4.x) 在 visual_parameters.yaml 中逐 link 给出
        # mesh_offset（xyz + rpy，!degrees 已转弧度）；旧版才走下面的硬编码分支。
        mesh_offset = visual_params["mesh_files"][mesh_key].get("mesh_offset")
        if mesh_offset:
            return pose_from_xyz_rpy(
                xyz=tuple(
                    float(mesh_offset.get(k, 0.0)) * self.length_scale
                    for k in ("x", "y", "z")
                ),
                rpy=tuple(
                    float(mesh_offset.get(k, 0.0)) for k in ("roll", "pitch", "yaw")
                ),
            )
        offsets = physical_params.get("offsets", {})
        if mesh_key in ("base", "shoulder"):
            return pose_from_xyz_rpy(rpy=(0.0, 0.0, np.pi))
        if mesh_key == "upper_arm":
            return pose_from_xyz_rpy(
                xyz=(
                    0.0,
                    0.0,
                    float(offsets.get("shoulder_offset", 0.0)) * self.length_scale,
                ),
                rpy=(np.pi / 2.0, 0.0, -np.pi / 2.0),
            )
        if mesh_key == "forearm":
            return pose_from_xyz_rpy(
                xyz=(
                    0.0,
                    0.0,
                    float(offsets.get("elbow_offset", 0.0)) * self.length_scale,
                ),
                rpy=(np.pi / 2.0, 0.0, -np.pi / 2.0),
            )
        if mesh_key == "wrist_1":
            offset = visual_params["mesh_files"][mesh_key].get("visual_offset", 0.0)
            return pose_from_xyz_rpy(
                xyz=(0.0, 0.0, float(offset) * self.length_scale),
                rpy=(np.pi / 2.0, 0.0, 0.0),
            )
        if mesh_key == "wrist_2":
            offset = visual_params["mesh_files"][mesh_key].get("visual_offset", 0.0)
            return pose_from_xyz_rpy(
                xyz=(0.0, 0.0, float(offset) * self.length_scale)
            )
        if mesh_key == "wrist_3":
            section = visual_params["mesh_files"][mesh_key]
            if "visual_offset_xyz" in section:
                offset = tuple(float(v) for v in str(section["visual_offset_xyz"]).split())
            else:
                offset = (0.0, 0.0, float(section.get("visual_offset", 0.0)))
            offset = tuple(v * self.length_scale for v in offset)
            return pose_from_xyz_rpy(xyz=offset, rpy=(np.pi / 2.0, 0.0, 0.0))
        return np.eye(4, dtype=np.float64)

    def _load_single_mesh(self, mesh_path: Path):
        if mesh_path.suffix.lower() == ".dae":
            try:
                return _load_dae_mesh(mesh_path)
            except Exception as exc:
                raise RuntimeError(f"Failed to load UR DAE mesh {mesh_path}: {exc}") from exc

        try:
            import trimesh
        except ImportError as exc:
            raise RuntimeError(
                "Kinematic robot visualization requires trimesh to load non-DAE "
                "UR meshes. Install the project visualization dependencies before "
                "enabling robot_visualization."
            ) from exc

        try:
            return _as_mesh(trimesh.load(mesh_path, force="mesh"))
        except Exception as exc:
            raise RuntimeError(f"Failed to load UR mesh {mesh_path}: {exc}") from exc

    def _load_meshes(self) -> List[OverlayMesh]:
        visual_path = self.description_root / "config" / self.ur_type / "visual_parameters.yaml"
        physical_path = self.description_root / "config" / self.ur_type / "physical_parameters.yaml"
        if not visual_path.exists():
            raise FileNotFoundError(f"UR visual parameters file not found: {visual_path}")
        visual_params = _load_yaml(visual_path)
        physical_params = _load_yaml(physical_path) if physical_path.exists() else {}

        meshes = []
        for link_name, mesh_key in LINK_VISUALS:
            uri = _mesh_uri(visual_params, mesh_key, self.mesh_kind)
            mesh_path = _resolve_package_path(self.description_root, uri)
            try:
                mesh = self._load_single_mesh(mesh_path)
            except RuntimeError:
                fallback_uri = _mesh_uri(visual_params, mesh_key, "collision")
                fallback_path = _resolve_package_path(self.description_root, fallback_uri)
                mesh = self._load_single_mesh(fallback_path)
                print(
                    f"[KinematicRobotOverlay] Falling back to collision mesh for "
                    f"{mesh_key}: {fallback_path}"
                )

            vertices = (
                np.asarray(mesh.vertices, dtype=np.float32) * self.length_scale
            )
            normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32).reshape(-1)
            colors = _vertex_colors(
                mesh,
                self.color,
                self.use_mesh_colors,
                mesh_path,
                renderer_color_gamma=self.renderer_color_gamma,
            )
            meshes.append(
                OverlayMesh(
                    link_name=link_name,
                    vertices=vertices,
                    normals=normals,
                    faces=faces,
                    colors=colors,
                    visual_origin=self._visual_origin(mesh_key, physical_params, visual_params),
                )
            )
        return meshes

    def target_to_tool0(self, target_pose: np.ndarray) -> np.ndarray:
        return target_pose @ np.linalg.inv(self.tool0_to_target)

    def update_target(self, target_pose: np.ndarray):
        solution = self.kinematics.solve_ik(self.target_to_tool0(target_pose))
        self.last_solution = solution
        if not solution.converged:
            if self._warn_countdown <= 0:
                print(
                    "[KinematicRobotOverlay] IK did not fully converge: "
                    f"pos_err={solution.position_error:.4f}, "
                    f"rot_err={solution.orientation_error:.4f}, "
                    f"iters={solution.iterations}"
                )
                self._warn_countdown = 120
            else:
                self._warn_countdown -= 1
        return solution

    def update_target_from_pos_quat(self, pos, quat_wxyz):
        return self.update_target(pose_from_pos_quat(pos, quat_wxyz))

    def transformed_meshes(self) -> List[Tuple[OverlayMesh, np.ndarray, np.ndarray]]:
        link_transforms = self.kinematics.fk()
        transformed = []
        for mesh in self.meshes:
            transform = link_transforms[mesh.link_name] @ mesh.visual_origin
            rot = transform[:3, :3]
            vertices = (mesh.vertices.astype(np.float64) @ rot.T + transform[:3, 3]).astype(np.float32)
            normals = (mesh.normals.astype(np.float64) @ rot.T).astype(np.float32)
            transformed.append((mesh, vertices, normals))
        return transformed
