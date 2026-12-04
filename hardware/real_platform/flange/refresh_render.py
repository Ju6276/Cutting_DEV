"""Refresh visual geometry using current body-local meshes and current scene FK."""
from pathlib import Path
import gzip,json,struct
import numpy as np,mujoco
p=Path(__file__).parent.parent
m=mujoco.MjModel.from_xml_path(str(p/'scene/scene.xml'))
d=mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m,d,m.key('real_start').id);mujoco.mj_forward(m,d)
rows=json.loads(gzip.decompress((p/'render/robot_meshes_local.json.gz').read_bytes()))
for row in rows:
 b=m.body(row['name']).id;v=np.array(row['vertices'])
 if row['name']=='user_ur_adapter':
  blob=(p/'scene/meshes/flange.stl').read_bytes();n=struct.unpack_from('<I',blob,80)[0]
  tri=np.array([struct.unpack_from('<12fH',blob,84+50*i)[3:12] for i in range(n)]).reshape(-1,3)
  v,indices=np.unique(tri,axis=0,return_inverse=True);row['faces']=indices.reshape(-1,3).tolist()
 row['vertices']=(v@d.xmat[b].reshape(3,3).T+d.xpos[b]).tolist()
(p/'render/robot_meshes_real.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0))
b=m.body('ati_sensing_frame').id
report={'sensor_origin_world_m':d.xpos[b].tolist(),'sensor_axes_columns_world':d.xmat[b].reshape(3,3).tolist(),'knife_tip_world_m':d.xpos[m.body('knife_tip').id].tolist(),'adapter_origin_world_m':d.xpos[m.body('user_ur_adapter').id].tolist()}
(p/'flange/render_frames.json').write_text(json.dumps(report,indent=2)+'\n')
