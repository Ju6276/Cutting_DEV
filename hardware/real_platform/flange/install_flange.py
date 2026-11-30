"""Install the user's pinned PLA adapter in the standalone real scene only."""
from pathlib import Path
import argparse,json,hashlib,xml.etree.ElementTree as ET
import numpy as np
import trimesh as tm

HERE=Path(__file__).parent

def circles(mesh,z):
    section=mesh.section([0,0,1],[0,0,z]);result=[]
    for curve in section.discrete:
        x,y=curve[:-1,:2].T
        q=np.linalg.lstsq(np.column_stack([2*x,2*y,np.ones(len(x))]),x*x+y*y,rcond=None)[0]
        rad=np.sqrt(q[2]+q[0]**2+q[1]**2)
        result.append([float(q[0]),float(q[1]),float(rad)])
    return np.array(result)

def points(radius,angles):
    a=np.radians(angles);return radius*np.column_stack([np.cos(a),np.sin(a)])

def match(actual,expected):
    from scipy.optimize import linear_sum_assignment
    costs=np.linalg.norm(actual[:,None,:]-expected[None,:,:],axis=-1)
    ii,jj=linear_sum_assignment(costs)
    assert len(ii)==len(actual)==len(expected)
    return float(costs[ii,jj].max())

def install(scene, report_path=None):
    scene=Path(scene)
    asset_xml=ET.parse(scene/'scene.xml')
    def mesh_path(name):
        return scene/next(node.get('file') for node in asset_xml.findall('.//asset/mesh') if node.get('name')==name)
    src=HERE/'UR_10.stl';mesh=tm.load(src,force='mesh')
    assert mesh.is_volume and mesh.is_watertight
    ur=circles(mesh,-10);ur=ur[(ur[:,2]>3)&(ur[:,2]<4),:2]
    ur_expected=points(25,[45,135,225,315])
    ati=circles(mesh,45);ati=ati[(ati[:,2]>1)&(ati[:,2]<2),:2]
    ati_expected=points(19.62,[50,70,170,190,290,310])
    pin_ur=circles(mesh,-17);pin_ur=pin_ur[pin_ur[:,2]<4][0]
    pin_ati=circles(mesh,48.5)[0]
    assert match(ur,ur_expected)<.03
    assert match(ati,ati_expected)<.03
    assert np.linalg.norm(pin_ur[:2]-[0,-25])<.03
    assert np.linalg.norm(pin_ati[:2]-[19.622,0])<.03
    holder=tm.load(mesh_path('holder'));holder.apply_scale(1000)
    h=circles(holder,1);h=h[(h[:,2]>1)&(h[:,2]<2),:2]
    # Existing holder clocking +90 degrees, retained as physically drilled.
    R=np.array([[0,-1],[1,0]])
    h_sensor=h@R.T;tool_expected=points(14.1,[40,80,160,200,280,320])
    assert match(h_sensor,tool_expected)<.03
    # Keep supplied STL byte-for-byte; export metres with UR mating face at tool0 z=0.
    mesh.apply_translation([0,0,15]);mesh.apply_scale(.001);mesh.density=1240
    mesh.export(mesh_path('flange'))
    tree=ET.parse(scene/'scene.xml');root=tree.getroot()
    body=lambda name:root.find('.//body[@name="'+name+'"]')
    adapter=body('user_ur_adapter');old=adapter.find('inertial');adapter.remove(old)
    I=mesh.moment_inertia
    ET.SubElement(adapter,'inertial',pos=' '.join(map(str,mesh.center_mass)),mass=str(mesh.mass),fullinertia=' '.join(map(str,[I[0,0],I[1,1],I[2,2],I[0,1],I[0,2],I[1,2]])))
    body('ati_mini45_body').set('pos','0 0 0.07085')
    body('ati_sensing_frame').set('quat','1 0 0 0')
    # ATI drawing: sensing origin 3.5 mm from mounting face, 12.2 mm from tool face.
    body('ati_sensing_frame').set('pos','0 0 -0.00435')
    body('knife_mount').set('pos','0 0 0.0122')
    body('knife_mount').set('quat','0.7071067811865476 0 0 0.7071067811865475')
    tree.write(scene/'scene.xml',encoding='unicode')
    cfgpath=scene/'config.json';cfg=json.loads(cfgpath.read_text())
    cfg.update(revision='real_platform_pinned_flange_v2',tool_status='User UR_10 PLA adapter; existing holder clocked +90 deg about ATI Z. Knife direction is ATI -X, not final forward +Y; new holder pending.',assembly_axes='UR tool0 -Y dowel; ATI +X dowel; ATI +Y is the forward reference',sensor_origin='ATI drawing 9230-05-1315: 3.5 mm from mounting face',flange_material='PLA; solid density estimate 1240 kg/m3, infill unmeasured')
    cfgpath.write_text(json.dumps(cfg,indent=2)+'\n')
    report={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'source_units':'mm, inferred from UR diameter 63 and hole PCD50','watertight':True,'ur_mating_plane_stl_z_mm':-15,'ati_mating_plane_stl_z_mm':48,'mating_plane_separation_mm':63,'ur_pin_center_xy_mm':pin_ur[:2].tolist(),'ati_pin_center_xy_mm':pin_ati[:2].tolist(),'ur_screw_centers_mm':ur.tolist(),'ati_mount_screw_centers_mm':ati.tolist(),'existing_holder_centers_in_ati_frame_mm':h_sensor.tolist(),'ur_max_center_error_mm':match(ur,ur_expected),'ati_mount_max_center_error_mm':match(ati,ati_expected),'holder_tool_side_max_center_error_mm':match(h_sensor,tool_expected),'pins_protrusion_mm':{'UR':4,'ATI':2},'nominal_receiver_pin_holes_mm':{'UR_diameter':6,'UR_depth':6.2,'ATI_diameter':3,'ATI_depth':5},'adapter_volume_cm3':mesh.volume*1e6,'estimated_solid_PLA_mass_kg':mesh.mass,'density_kg_m3':1240,'center_of_mass_tool0_m':mesh.center_mass.tolist(),'inertia_kg_m2':I.tolist(),'old_holder_clocking_deg':90,'knife_direction_in_ati_frame':[-1,0,0],'ati_forward_axis':[0,1,0],'limits':'Hole centres checked against nominal drawings. Receiver components are geometric envelopes, not fully machined CAD. No thread/tolerance/fastener or hardware fit validation; retain original lower holder without adding new pin features.'}
    (Path(report_path) if report_path else HERE/'alignment.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scene',type=Path,default=HERE.parent/'scene');args=parser.parse_args()
    print(json.dumps(install(args.scene),indent=2))
