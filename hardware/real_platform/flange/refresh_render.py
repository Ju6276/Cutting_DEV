"""Update the real render snapshot from the recorded pre-flange snapshot and both FKs."""
from pathlib import Path
import gzip,json,xml.etree.ElementTree as ET,subprocess
import numpy as np,mujoco,trimesh as tm
p=Path(__file__).parent.parent
repo=p.parents[1]
# Fixed provenance of the previously published scene; no repeated in-place transforms.
old_commit='8d8010b'
def oldfile(name):return subprocess.check_output(['git','show',old_commit+':hardware/real_platform/'+name],cwd=repo)
x=ET.fromstring(oldfile('scene/scene.xml'))
for node in x.findall('.//asset/mesh'):node.set('file',str((p/'scene'/node.get('file')).resolve()))
oldm=mujoco.MjModel.from_xml_string(ET.tostring(x,encoding='unicode'));newm=mujoco.MjModel.from_xml_path(str(p/'scene/scene.xml'))
def state(m):
 d=mujoco.MjData(m);mujoco.mj_resetDataKeyframe(m,d,m.key('real_start').id);mujoco.mj_forward(m,d);return d
od=state(oldm);nd=state(newm)
rows=json.loads(gzip.decompress(oldfile('render/robot_meshes_real.json.gz')))
for a in rows:
 name=a['name'];oi=oldm.body(name).id;ni=newm.body(name).id
 Ro=od.xmat[oi].reshape(3,3);Rn=nd.xmat[ni].reshape(3,3)
 if name=='user_ur_adapter':
  mesh=tm.load(p/'scene/meshes/flange.stl');v=mesh.vertices; a['faces']=mesh.faces.tolist();a['color']=[.76,.77,.78]
 else:v=(np.asarray(a['vertices'])-od.xpos[oi])@Ro
 a['vertices']=(v@Rn.T+nd.xpos[ni]).tolist()
(p/'render/robot_meshes_real.json.gz').write_bytes(gzip.compress(json.dumps(rows).encode(),mtime=0))
body=newm.body('ati_sensing_frame').id
report={'sensor_origin_world_m':nd.xpos[body].tolist(),'sensor_axes_columns_world':nd.xmat[body].reshape(3,3).tolist(),'knife_tip_world_m':nd.xpos[newm.body('knife_tip').id].tolist(),'adapter_origin_world_m':nd.xpos[newm.body('user_ur_adapter').id].tolist()}
(p/'flange/render_frames.json').write_text(json.dumps(report,indent=2)+'\n')
print('Render snapshot transformed using FK; new adapter mesh inserted without added parts.')
