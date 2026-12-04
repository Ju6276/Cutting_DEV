"""The user camera stand is opposite the robot and projects outside the table."""
from pathlib import Path
import gzip, json
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'hardware/real_platform'

def test_stand_relocation_preserves_shapes_and_leaves_tabletop_overhead_clear():
    report=json.loads((ROOT/'camera_support/placement.json').read_text())
    meshes=json.loads(gzip.decompress((ROOT/'camera_support/meshes.json.gz').read_bytes()))
    assert report['platform_solids']==19
    assert report['added_support_solids']==len(meshes)==7
    R=np.diag(report['source_to_world_mm']['rotation'])
    t=np.array(report['source_to_world_mm']['translation'])
    assert np.linalg.det(R)==1
    for part,mesh in zip(report['parts'],meshes):
        a,b=part['source'],part['placed']
        np.testing.assert_allclose(np.array(a['center_mm'])@R.T+t,b['center_mm'],atol=1e-5)
        np.testing.assert_allclose(np.subtract(a['max_mm'],a['min_mm']),
                                   np.subtract(b['max_mm'],b['min_mm']),atol=1e-6)
        assert abs(a['volume_mm3']-b['volume_mm3'])<.01
        v=np.array(mesh['vertices'])
        assert v[:,0].min()>=.49-1e-7
        if mesh['role'].startswith(('upper_arm','crossbar','upright')):
            # These elevated parts must lie beyond the +600 mm table edge.
            assert v[:,0].min()>.6
        np.testing.assert_allclose(v.min(0)*1000,b['min_mm'],atol=.4)
        np.testing.assert_allclose(v.max(0)*1000,b['max_mm'],atol=.4)

def test_camera_support_is_fixed_and_collision_proxies_match_individual_profiles():
    m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/scene.xml'))
    d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('real_start').id);mujoco.mj_forward(m,d)
    assert m.nq==m.nv==6
    assert m.body('camera_support').dofnum==0
    assert d.ncon==0
    meshes=json.loads(gzip.decompress((ROOT/'camera_support/meshes.json.gz').read_bytes()))
    for row in meshes:
        v=np.array(row['vertices']);name='camera_support_'+str(row['id'])
        g=m.geom(name+'_collision')
        np.testing.assert_allclose(g.pos,(v.min(0)+v.max(0))/2,atol=1e-12)
        np.testing.assert_allclose(g.size,np.ptp(v,axis=0)/2,atol=1e-12)
        assert g.contype and g.conaffinity
        assert m.geom(name+'_visual').contype==0
    config=json.loads((ROOT/'scene/config.json').read_text())
    np.testing.assert_array_equal(d.qpos,config['q_initial_rad'])
    np.testing.assert_allclose(m.body('base_link').pos,[-.47,0,.003],atol=1e-12)


def test_current_scene_exports_without_legacy_robot_bundle(tmp_path):
    import subprocess, sys
    output=tmp_path/'export'
    subprocess.run([sys.executable,str(ROOT/'sources/build_real_scene.py'),
                    '--output',str(output)],check=True,capture_output=True)
    assert (output/'scene.xml').read_bytes()==(ROOT/'scene/scene.xml').read_bytes()
    assert json.loads((output/'checks.json').read_text())['status']=='passed'
    assert (output/'meshes/camera_support_25.stl').is_file()
    assert (output/'meshes/flange.stl').read_bytes()==(ROOT/'scene/meshes/flange.stl').read_bytes()


def test_render_refresh_uses_current_geometry_without_git_history(tmp_path):
    import shutil,subprocess,sys
    target=tmp_path/'platform'
    shutil.copytree(ROOT,target,ignore=shutil.ignore_patterns('cad','camera_support','__pycache__'))
    before=json.loads(gzip.decompress((target/'render/robot_meshes_real.json.gz').read_bytes()))
    subprocess.run([sys.executable,str(target/'flange/refresh_render.py')],check=True,capture_output=True)
    after=json.loads(gzip.decompress((target/'render/robot_meshes_real.json.gz').read_bytes()))
    for a,b in zip(before,after):
        assert a['name']==b['name']
        at=np.array(a['vertices'])[a['faces']]
        bt=np.array(b['vertices'])[b['faces']]
        np.testing.assert_allclose(at,bt,atol=2e-8,rtol=0)
    snapshot=(target/'render/robot_meshes_real.json.gz').read_bytes()
    subprocess.run([sys.executable,str(target/'flange/refresh_render.py')],check=True,capture_output=True)
    assert (target/'render/robot_meshes_real.json.gz').read_bytes()==snapshot
