"""The mass and density written in the task scenes must reach PhysX."""

from __future__ import annotations

import copy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from handson.sim.isaaclab.authored_inertials import (
    AUTHORED_BODY_INERTIALS,
    apply_authored_inertials,
)
from test_isaaclab_task_layout import _PACKAGE_ROOT, _load_task_preview_module


def _task_preview(tmp_path: Path, *, lab3: bool = False):
    loader = tmp_path / "loader"
    loader.mkdir()
    # Some scenes read the robot include even without the robot physics.
    (loader / "robot.xml").write_text("<mujoco/>", encoding="utf-8")
    task_preview = _load_task_preview_module(loader)
    task_preview._CACHE_DIR = tmp_path / "cache"
    task_preview._XML_DIR = _PACKAGE_ROOT / "sim" / "envs" / "xmls"
    task_preview.is_lab3 = lambda: lab3
    return task_preview


def _compile_from_geoms(mujoco, prepared: Path, root: ET.Element, name: str):
    """Have MuJoCo infer the body inertial from the original geoms."""
    source = next(body for body in root.iter("body") if body.get("name") == name)
    meshes = {
        mesh.get("name") or Path(mesh.get("file", "")).stem: mesh
        for mesh in root.iter("mesh")
    }
    single = ET.Element("mujoco")
    for tag in ("compiler", "default"):
        single.extend(copy.deepcopy(element) for element in root.findall(tag))
    asset = ET.SubElement(single, "asset")
    body = ET.SubElement(ET.SubElement(single, "worldbody"), "body", name=name)
    ET.SubElement(body, "freejoint")
    used: set[str] = set()
    for geom in source.findall("geom"):
        # Collision masks do not disable mass. In T36, eight of the spoon's
        # mass-bearing geoms have both contype and conaffinity set to zero.
        geom = copy.deepcopy(geom)
        geom.attrib.pop("material", None)
        body.append(geom)
        mesh_name = geom.get("mesh")
        if mesh_name and mesh_name not in used:
            used.add(mesh_name)
            asset.append(copy.deepcopy(meshes[mesh_name]))
    path = prepared.with_name(f"single_{name}.xml")
    ET.ElementTree(single).write(path)
    return mujoco.MjModel.from_xml_path(str(path))


def _inertia_matrix(mujoco, quat, diagonal) -> np.ndarray:
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, np.asarray(quat, dtype=float))
    rotation = rotation.reshape(3, 3)
    return rotation @ np.diag(diagonal) @ rotation.T


@pytest.mark.parametrize("task_name", sorted(AUTHORED_BODY_INERTIALS))
def test_prepared_scene_carries_the_authored_inertials(
    tmp_path: Path, task_name: str
) -> None:
    mujoco = pytest.importorskip("mujoco")
    prepared = _task_preview(tmp_path).prepare_task_mjcf(task_name, first_physx_safe=True)
    root = ET.parse(prepared).getroot()
    bodies = {body.get("name"): body for body in root.iter("body")}

    for name in AUTHORED_BODY_INERTIALS[task_name]:
        inertials = bodies[name].findall("inertial")
        assert len(inertials) == 1, name
        values = {
            key: np.asarray(inertials[0].get(key).split(), dtype=float)
            for key in ("mass", "pos", "quat", "diaginertia")
        }
        model = _compile_from_geoms(mujoco, prepared, root, name)
        np.testing.assert_allclose(
            values["mass"], model.body_mass[1], rtol=1e-6, err_msg=name
        )
        np.testing.assert_allclose(
            values["pos"], model.body_ipos[1], atol=1e-7, err_msg=name
        )
        expected = _inertia_matrix(mujoco, model.body_iquat[1], model.body_inertia[1])
        np.testing.assert_allclose(
            _inertia_matrix(mujoco, values["quat"], values["diaginertia"]),
            expected,
            atol=1e-5 * np.abs(expected).max(),
            err_msg=name,
        )


def test_comb03_retains_lid_and_box_masses(tmp_path: Path) -> None:
    preview = _task_preview(tmp_path)
    task = "eval_comb03_pass_block_and_close_box"
    scene = preview.prepare_task_mjcf(task, first_physx_safe=True)
    root = ET.parse(scene)
    for name, kg in (("Box_lid", 0.04), ("Clear_Box", 0.09)):
        inertial = root.find(f".//body[@name='{name}']/inertial")
        assert inertial is not None
        assert float(inertial.attrib["mass"]) == pytest.approx(kg)


def test_lab3_peg_scene_keeps_its_original_import_path(tmp_path: Path) -> None:
    preview = _task_preview(tmp_path, lab3=True)
    task = "t09_insert_peg"
    scene = preview.prepare_task_mjcf(task)
    root = ET.parse(scene)
    for name in AUTHORED_BODY_INERTIALS[task]:
        body = root.find(f".//body[@name='{name}']")
        assert body is not None and body.find("inertial") is None
    assert preview.task_usd_cache_dir(task, scene).parent.name == task


def test_only_affected_scenes_get_a_new_usd_cache(tmp_path: Path) -> None:
    preview = _task_preview(tmp_path)
    affected = "eval_comb03_pass_block_and_close_box"
    assert preview.task_usd_cache_dir(affected).name != affected
    assert preview.task_usd_cache_dir("t03_cover_box").name == "t03_cover_box"


def test_explicit_inertials_take_precedence() -> None:
    root = ET.fromstring(
        "<mujoco><worldbody><body name='ycb11_mug'>"
        "<inertial mass='0.2' pos='0 0 0' diaginertia='1 1 1'/>"
        "</body></worldbody></mujoco>"
    )
    before = ET.tostring(root)
    assert apply_authored_inertials(root, "eval_flex01_compress_sponge_into_mug") == 0
    assert ET.tostring(root) == before


def test_a_renamed_body_is_reported() -> None:
    task_name = "eval_comb03_pass_block_and_close_box"
    root = ET.fromstring("<mujoco><worldbody><body name='Box_lid'/></worldbody></mujoco>")
    with pytest.raises(RuntimeError, match="Clear_Box"):
        apply_authored_inertials(root, task_name)


def test_tasks_without_lost_masses_are_untouched() -> None:
    root = ET.fromstring("<mujoco><worldbody><body name='Box_lid'/></worldbody></mujoco>")
    before = ET.tostring(root)
    assert apply_authored_inertials(root, "t03_cover_box") == 0
    assert ET.tostring(root) == before
