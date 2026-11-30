"""Load the portable scene and verify the selected pose; never command hardware."""
from pathlib import Path
import argparse, json, xml.etree.ElementTree as ET
import mujoco
import numpy as np


def verify(scene_dir):
    scene_dir = Path(scene_dir).resolve()
    config = json.loads((scene_dir / 'config.json').read_text())
    xml = ET.parse(scene_dir / 'scene.xml')
    for node in xml.findall('.//asset/mesh'):
        name = Path(node.get('file'))
        assert not name.is_absolute(), name
        assert (scene_dir / name).is_file(), name
    model = mujoco.MjModel.from_xml_path(str(scene_dir / 'scene.xml'))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key('real_start').id)
    mujoco.mj_forward(model, data)
    q = np.asarray(config['q_initial_rad'])
    np.testing.assert_array_equal(data.qpos, q)
    assert np.all(q >= model.jnt_range[:, 0]) and np.all(q <= model.jnt_range[:, 1])
    np.testing.assert_allclose(model.body('base_link').pos, config['base_position_m'], atol=1e-12)
    initial_tcp = data.xpos[model.body('knife_control').id].copy()
    assert data.ncon == 0, 'Initial collision found'
    kp = np.array([500, 500, 500, 250, 250, 250])
    kd = np.array([60, 60, 60, 25, 25, 25])
    max_error = 0.
    for _ in range(round(2 / model.opt.timestep)):
        mujoco.mj_forward(model, data)
        data.ctrl[:] = np.clip(kp * (q - data.qpos) - kd * data.qvel + data.qfrc_bias,
                               model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1])
        mujoco.mj_step(model, data)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
        assert not any(c.dist < -1e-5 for c in data.contact), 'Penetrating contact'
        max_error = max(max_error, float(np.max(np.abs(data.qpos - q))))
    assert max_error < 1e-3
    assert not any(w.number for w in data.warning)
    return {'status': 'passed', 'mujoco_version': mujoco.__version__,
            'relative_assets_verified': True, 'exact_keyframe_verified': True,
            'q_deg': np.degrees(q).tolist(), 'initial_knife_control_m': initial_tcp.tolist(),
            'hold_simulated_seconds': 2, 'max_joint_error_rad': max_error,
            'scope': 'rigid-body diagnostic PD hold; not FDCC, cutting or hardware validation'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', type=Path, default=Path(__file__).parent / 'scene')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = verify(args.scene)
    text = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + '\n')
    print(text)
