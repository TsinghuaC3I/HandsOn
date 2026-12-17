"""CPU tests for supplement indexing and integrity checks. No downloads."""
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest

from states import episode_index, read_episode, read_render_inputs


def write_shard(root, **changes):
    data = io.BytesIO()
    np.savez(data, physx_control_step=np.arange(3)[:, None])
    meta = dict(episode_index=15401, frames=3, source_task="test",
                npz_sha256=hashlib.sha256(data.getvalue()).hexdigest(),
                render_metadata_sha256="abc")
    meta.update(changes)
    with zipfile.ZipFile(root / "states-00077.zip", "w") as z:
        z.writestr("e015401.npz", data.getvalue())
        z.writestr("e015401.json", json.dumps(meta))
    return meta


def test_public_index_and_frame_zero(tmp_path):
    write_shard(tmp_path)
    meta, states = read_episode(tmp_path, "e015401")
    assert meta["episode_index"] == 15401
    np.testing.assert_array_equal(states["physx_control_step"][:, 0], [0, 1, 2])


@pytest.mark.parametrize("name", ["e018000", "15401", "../e015401", "e-00001"])
def test_bad_index(name):
    with pytest.raises(ValueError):
        episode_index(name)


@pytest.mark.parametrize("change", [{"episode_index": 15400}, {"frames": 2}, {"npz_sha256": "bad"}])
def test_reject_inconsistent_metadata(tmp_path, change):
    write_shard(tmp_path, **change)
    with pytest.raises(ValueError):
        read_episode(tmp_path, "e015401")


def test_reject_wrong_camera_inputs(tmp_path):
    meta = write_shard(tmp_path)
    with zipfile.ZipFile(tmp_path / "render-inputs.zip", "w") as z:
        z.writestr("e015401.json", json.dumps(dict(meta, render_metadata_sha256="wrong")))
    with pytest.raises(ValueError, match="render_metadata_sha256"):
        read_render_inputs(tmp_path, meta)
