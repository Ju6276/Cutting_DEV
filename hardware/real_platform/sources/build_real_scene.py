"""Build isolated real-platform candidate; no training/source bundle mutation."""
import json,sys,struct,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
import mujoco
import argparse
parser=argparse.ArgumentParser()
parser.add_argument('--robot-bundle',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root),str(root/'backends/mujoco/scripts')]
from prepare_robot import adjacent_collision_pairs
from cutting_world_model.robot_platform import RobotPlatform,frame_poses
p=Path(__file__).parent;out=args.output.resolve();out.mkdir(parents=True,exist_ok=True);assets=out/'assets';assets.mkdir(exist_ok=True)
platform=args.robot_bundle.resolve()
old=mujoco.MjModel.from_binary_path(str(platform/'robot.mjb'))
# Recover missing original UR collision meshes from the frozen compiled model.
# MuJoCo recentres/rotates mesh coordinates on import; invert that conversion.
for i in range(7):
 R=np.empty(9);mujoco.mju_quat2Mat(R,old.mesh_quat[i]);v=old.mesh_vert[old.mesh_vertadr[i]:old.mesh_vertadr[i]+old.mesh_vertnum[i]]@R.reshape(3,3).T+old.mesh_pos[i]
 f=old.mesh_face[old.mesh_faceadr[i]:old.mesh_faceadr[i]+old.mesh_facenum[i]]
 path=assets/(old.mesh(i).name+'.stl')
 with path.open('wb') as file:
  file.write(b'recovered compiled collision geometry'.ljust(80,b'\0'));file.write(struct.pack('<I',len(f)))
  for face in f:
   tri=v[face];n=np.cross(tri[1]-tri[0],tri[2]-tri[0]);n/=max(np.linalg.norm(n),1e-20)
   file.write(struct.pack('<12fH',*n,*tri.flatten(),0))
text=(platform/'robot_physics.urdf').read_text()
for i in range(7):text=text.replace('/opt/ros/noetic/share/ur_description/meshes/ur10e/collision/'+old.mesh(i).name+'.stl',str(assets/(old.mesh(i).name+'.stl')))
xml=ET.fromstring(text);meta=json.loads((platform/'platform.json').read_text());layout=json.loads((p/'robot_layout.json').read_text());q0=np.array(layout['table_pose']['q_rad']);q=q0.copy();q[0]+=np.pi/2
spec=mujoco.MjSpec.from_string(text);spec.option.timestep=.001;spec.option.gravity[:]=[0,0,-9.8];spec.option.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST
for first,second in adjacent_collision_pairs(xml,meta['robot_base']):spec.add_exclude(bodyname1=first,bodyname2=second)
# Reuse the existing six torque actuators and their effort limits.
for i,name in enumerate(meta['joint_names']):
 spec.add_actuator(name=name+'_torque',target=name,trntype=mujoco.mjtTrn.mjTRN_JOINT,gainprm=[1]+[0]*9,gear=[1,0,0,0,0,0],ctrllimited=True,ctrlrange=list(old.actuator_ctrlrange[i]))
base=next(b for b in spec.bodies if b.name=='base_link');base.pos[:]=[-.47,0,.003];base.quat[:]=[np.sqrt(.5),0,0,-np.sqrt(.5)]
world=spec.worldbody
# Table coordinates: centre XY zero, top Z zero. Non-overlapping boxes preserve the side opening.
def box(name,center,half,color,body=world):
 return body.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_BOX,pos=center,size=half,rgba=color,friction=[.2,.005,.0001])
wood=[.48,.31,.17,1];metal=[.55,.58,.62,1]
box('wood_main',[.13,0,-.006],[.47,.60,.006],wood)
box('wood_left_near',[-.47,-.365,-.006],[.13,.235,.006],wood)
box('wood_left_far',[-.47,.365,-.006],[.13,.235,.006],wood)
plate=world.add_body(name='mounting_plate');box('mounting_plate_geom',[-.47,0,-.0045],[.13,.13,.0075],metal,plate)
# The base is rigidly fastened to the plate; this pair is not a free contact.
for name in ['base_link','base_link_inertia']:spec.add_exclude(bodyname1=name,bodyname2='mounting_plate')
solids=json.loads((p/'solids.json').read_text())
for a in solids:
 if a['id'] in [16,17]:continue
 lo=np.array(a['bounds']['min']);hi=np.array(a['bounds']['max']);center=((lo+hi)/2-np.array([532.078475736152,522.5,57.421524263848]))/1000
 # Conservative solid-box collision proxy for profile/caster outer envelope.
 box('frame_envelope_'+str(a['id']),center,(hi-lo)/2000,metal)
spec.add_key(name='real_start',qpos=q,ctrl=np.zeros(6))
m=spec.compile();d=mujoco.MjData(m);d.qpos[:]=q;mujoco.mj_forward(m,d)
T=frame_poses(RobotPlatform.load(platform).metadata,q0)['knife_control'];tcp=m.body('knife_control').id
err=float(np.linalg.norm(d.xpos[tcp]-(T[:3,3]+[-.47,0,.003])))
assert err<1e-7,err
assert np.all((q>=m.jnt_range[:,0])&(q<=m.jnt_range[:,1]))
def contacts():
 return [{'first':m.geom(c.geom1).name,'second':m.geom(c.geom2).name,'distance_m':float(c.dist)} for c in d.contact]
initial=contacts();max_error=0.;max_speed=0.;unexpected=set()
kp=np.array([500,500,500,250,250,250]);kd=np.array([60,60,60,25,25,25])
for i in range(2000):
 mujoco.mj_forward(m,d);d.ctrl[:]=np.clip(kp*(q-d.qpos)-kd*d.qvel+d.qfrc_bias,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1]);mujoco.mj_step(m,d)
 assert np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()
 max_error=max(max_error,float(np.max(np.abs(q-d.qpos))));max_speed=max(max_speed,float(np.max(np.abs(d.qvel))))
 for c in contacts():
  if c['distance_m'] < -1e-5:unexpected.add((c['first'],c['second']))
mujoco.mj_saveModel(m,str(out/'scene.mjb'));saved_xml=ET.fromstring(spec.to_xml());saved_xml.find('keyframe/key').set('qpos',' '.join(format(float(x),'.17g') for x in q))
import shutil
for node in saved_xml.findall('.//asset/mesh'):
 source=Path(node.get('file'));target=assets/source.name
 if source.resolve()!=target.resolve():shutil.copy2(source,target)
 node.set('file','assets/'+source.name)
(out/'scene.xml').write_text(ET.tostring(saved_xml,encoding='unicode'))
config={'name':'real','revision':'real_platform_candidate_v1','status':'layout-and-rigid-body-test-only; awaiting measurements and redesigned tool','table_top_world_z_m':0,'base_position_m':[-.47,0,.003],'base_yaw_rad':float(-np.pi/2),'q_initial_rad':q.tolist(),'q_initial_deg':np.degrees(q).tolist(),'source_preview_q_rad':q0.tolist(),'J1_delta_rad':float(np.pi/2),'J2_to_J6_unchanged':True,'direction_evidence':'User selected simulation reference: prior simulation J1 +90 deg = 72.103866 deg; pendant 76.79 deg is a qualitative reference only','tool_bundle':str(platform),'training_enabled':False,'collisions':'table/plate exact box geometry; profile/caster conservative box envelopes; existing robot collision hulls','tool_status':'existing knife and flange, not redesigned Nakiri mount','food':'not simulated; preview asset only'}
(out/'config.json').write_text(json.dumps(config,indent=2))
report={'pose_equivalence_error_m':err,'joint_limits_passed':True,'initial_contacts':initial,'hold_simulated_seconds':2,'hold_control':'diagnostic joint PD plus model bias compensation, not FDCC or hardware servo validation','max_joint_error_rad':max_error,'max_joint_speed_rad_s':max_speed,'penetrating_contact_pairs':sorted(unexpected),'finite_state':True,'warnings':[int(w.number) for w in d.warning],'checks_do_not_cover':['full cutting trajectory','food dynamics','FDCC coupled cutting','real safety limits and cables','unmeasured flange/holder'],'status':'passed' if max_error<1e-3 and not unexpected else 'needs_review'}
(out/'checks.json').write_text(json.dumps(report,indent=2));print(json.dumps({'config':config,'checks':report},indent=2))

# Final current assembly: install the supplied pinned adapter and recheck the result.
sys.path.insert(0,str(p.parent/'flange'))
from install_flange import install
install(out, out/'flange_alignment.json')
sys.path.insert(0,str(p.parent/'camera_support'))
from install_support import install as install_camera_support
install_camera_support(out)
sys.path.insert(0,str(p.parent))
from verify_scene import verify
final_report=verify(out)
(out/'checks.json').write_text(json.dumps(final_report,indent=2)+'\n')
final_model=mujoco.MjModel.from_xml_path(str(out/'scene.xml'))
mujoco.mj_saveModel(final_model,str(out/'scene.mjb'))
print(json.dumps(final_report,indent=2))
