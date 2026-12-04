"""Geometry/frames of the user-supplied adapter; no hardware commands."""
from pathlib import Path
import json,struct
import numpy as np
import mujoco

ROOT=Path(__file__).resolve().parents[1]/'hardware/real_platform'

def triangles(path):
    blob=path.read_bytes();n=struct.unpack_from('<I',blob,80)[0]
    assert len(blob)==84+50*n
    return np.array([struct.unpack_from('<12fH',blob,84+50*i)[3:12] for i in range(n)]).reshape(-1,3,3)

def test_adapter_is_exact_user_mesh_with_mm_scale_and_mating_plane_offset():
    original=triangles(ROOT/'flange/UR_10.stl')
    exported=triangles(ROOT/'scene/meshes/flange.stl')
    np.testing.assert_allclose(exported,(original+[0,0,15])*.001,atol=5e-9,rtol=0)
    # Its axial protrusions are pins/registers, not extra adapter height.
    assert abs(exported[:,:,2].min()+.004)<1e-8
    assert abs(exported[:,:,2].max()-.065)<1e-8

def test_sensor_axes_reference_origin_and_existing_holder_clocking():
    m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/scene.xml'));d=mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m,d,m.key('real_start').id);mujoco.mj_forward(m,d)
    tf=lambda name:(d.xpos[m.body(name).id],d.xmat[m.body(name).id].reshape(3,3))
    p,R=tf('tool0');ps,Rs=tf('ati_sensing_frame');ph,Rh=tf('knife_mount')
    np.testing.assert_allclose(Rs,R,atol=1e-7)
    np.testing.assert_allclose(R.T@(ps-p),[0,0,.063+.0035],atol=1e-8)
    np.testing.assert_allclose(R.T@(ph-p),[0,0,.063+.0157],atol=1e-8)
    np.testing.assert_allclose(Rh[:,1],-Rs[:,0],atol=1e-7)
    assert Rs[0,1]>.98  # ATI +Y is the selected tabletop-forward reference.
    np.testing.assert_array_equal(d.qpos,json.loads((ROOT/'scene/config.json').read_text())['q_initial_rad'])
    assert d.ncon==0

def test_adapter_mass_uses_new_mesh_and_declared_solid_pla_density():
    tr=triangles(ROOT/'scene/meshes/flange.stl')
    volume=np.einsum('ij,ij->i',tr[:,0],np.cross(tr[:,1],tr[:,2])).sum()/6
    m=mujoco.MjModel.from_xml_path(str(ROOT/'scene/scene.xml'))
    assert abs(m.body_mass[m.body('user_ur_adapter').id]-volume*1240)<1e-7
    a=json.loads((ROOT/'flange/alignment.json').read_text())
    assert a['ur_max_center_error_mm']<.03
    assert a['ati_mount_max_center_error_mm']<.03
    assert a['holder_tool_side_max_center_error_mm']<.03
