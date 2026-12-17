#!/usr/bin/env python3
"""Prepare the pinned runtime's shader paths and per-camera wrist visibility."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_wrist_visibility_fix(root):
    # The published tar pins the collection-era camera calibration along with
    # its original shared mask. Backport only the per-sensor capture change.
    patch = Path(__file__).with_name('wrist_visibility.patch').resolve()
    # A runtime unpacked under a HandsOn checkout is a standalone patch root.
    # Otherwise git apply can skip every file outside its current prefix.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(root.resolve().parent))
    apply = ['git', 'apply', '--whitespace=nowarn']
    if subprocess.run([*apply, '--reverse', '--check', str(patch)], cwd=root,
                      env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode:
        subprocess.run([*apply, str(patch)], cwd=root, env=env, check=True)
    return sha(patch)


def prepare(root):
    try:
        from pxr import Sdf
    except ModuleNotFoundError:
        # Pip Isaac Sim exposes USD only after Kit initializes. For this CPU
        # path-only preparation, load its own USD extension in a fresh process.
        import importlib.util
        if os.environ.get('HANDSON_USD_PREPARE_BOOTSTRAPPED'):
            raise
        spec = importlib.util.find_spec('isaacsim')
        candidates = [path for base in ((spec.submodule_search_locations or []) if spec else [])
                      for path in Path(base).glob('extscache/omni.usd.libs-*')
                      if (path / 'pxr').is_dir()]
        if not candidates:
            raise RuntimeError('Isaac Sim USD extension is missing; install Isaac Sim 5.1')
        usd = sorted(candidates)[-1]
        env = os.environ.copy()
        env['PYTHONPATH'] = str(usd) + os.pathsep + env.get('PYTHONPATH', '')
        env['LD_LIBRARY_PATH'] = os.pathsep.join([str(usd / 'bin'),
            str(Path(sys.base_prefix) / 'lib'), env.get('LD_LIBRARY_PATH', '')])
        env['HANDSON_USD_PREPARE_BOOTSTRAPPED'] = '1'
        subprocess.run([sys.executable, __file__, str(root)], env=env, check=True)
        return
    visuals = Path(__file__).resolve().parent / 'visuals'
    sys.path.insert(0, str(visuals))
    from soft_glove_material_v12 import mdl_source
    mdl = mdl_source()
    bundle = root / 'assets/wuji2_photo_glove_link_v14'
    manifest_path = bundle / 'manifest.json'
    original_path = bundle / 'manifest.original.json'
    if not original_path.exists():
        shutil.copyfile(manifest_path, original_path)
    original = json.loads(original_path.read_text())
    if sha(mdl) != original['soft_cloth_v12']['mdl_source_sha256']:
        raise RuntimeError('OmniSurface.mdl differs from the validated Isaac Sim 5.1 shader')
    manifest = json.loads(manifest_path.read_text())
    relocations = []
    for item in manifest['links']:
        asset = bundle / item['asset']
        if sha(asset) != item['sha256']:
            raise RuntimeError('Changed asset: ' + str(asset))
        layer = Sdf.Layer.FindOrOpen(str(asset))
        changed = []
        def visit(path):
            spec = layer.GetObjectAtPath(path)
            if not isinstance(spec, Sdf.AttributeSpec) or not isinstance(spec.default, Sdf.AssetPath):
                return
            value = spec.default.path
            target = None
            if value.endswith('/OmniSurface.mdl'):
                target = str(mdl)
            elif value.startswith('/') and '/textures/' in value:
                texture = 'textures/' + value.rsplit('/textures/', 1)[-1]
                if texture not in manifest['dependencies']:
                    raise RuntimeError('Unexpected texture dependency: ' + value)
                target = '../' + texture
            if target is not None and target != value:
                spec.default = Sdf.AssetPath(target)
                changed.append(str(path))
        layer.Traverse('/', visit)
        if changed:
            layer.Save()
        item['sha256'] = sha(asset)
        relocations.append({'asset': item['asset'], 'asset_path_attributes_relocated': changed})
    manifest['portable_source_manifest_sha256'] = sha(original_path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
    profile_path = root / 'cloth_joint_profile_v14.json'
    profile = json.loads(profile_path.read_text())
    profile['bundle'] = str(bundle)
    profile['bundle_manifest_sha256'] = sha(manifest_path)
    profile_path.write_text(json.dumps(profile, indent=2) + '\n')
    for source in visuals.glob('*.py'):
        target = root / source.name
        if source.name == 'wuji2_appearance.py':
            target = root / 'source/dexjoco/dexjoco/sim/isaaclab/wuji2_appearance.py'
        shutil.copyfile(source, target)
    replay = root / 'source/scripts/replay_demos_zarr.py'
    text = replay.read_text()
    text = text.replace('task_root = Path(os.environ["DEXJOCO_WUJI2_VISUAL_REPORT"]).parents[2]',
                        'task_root = Path(os.environ["HANDSON_WUJI2_RUNTIME"])')
    replay.write_text(text)
    visibility_sha = apply_wrist_visibility_fix(root)
    receipt = {'source_manifest_sha256': sha(original_path), 'manifest_sha256': sha(manifest_path),
        'profile_sha256': sha(profile_path), 'mdl_sha256': sha(mdl),
        'wrist_visibility_patch_sha256': visibility_sha,
        'relocations': relocations, 'change_scope': 'Asset paths, runtime lookup and per-camera wrist visibility.'}
    (root / 'PORTABLE_RUNTIME.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: v for k, v in receipt.items() if k != 'relocations'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime', type=Path)
    prepare(parser.parse_args().runtime.resolve(strict=True))
