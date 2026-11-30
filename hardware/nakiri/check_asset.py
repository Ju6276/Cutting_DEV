from pathlib import Path
import json, xml.etree.ElementTree as ET
import numpy as np
import trimesh as tm
p=Path(__file__).parent;d=json.loads((p/'physical_properties.json').read_text())
parts={n:tm.load(p/'meshes'/f'{n}.stl') for n in d['components']}
checks=[]
for n,m in parts.items():
 assert m.is_volume and m.is_watertight and m.is_winding_consistent
 assert np.isfinite(m.face_normals).all()
 checks.append(n+': STL reimport closed, finite, positive volume')
for path in p.glob('*.urdf'):
 root=ET.parse(path).getroot()
 for v in root.findall('.//mesh'):assert (p/v.attrib['filename']).is_file()
 mass=float(root.find('.//mass').attrib['value']); assert mass>0
 attrs=root.find('.//inertia').attrib
 I=np.array([[float(attrs['ixx']),float(attrs['ixy']),float(attrs['ixz'])],[float(attrs['ixy']),float(attrs['iyy']),float(attrs['iyz'])],[float(attrs['ixz']),float(attrs['iyz']),float(attrs['izz'])]])
 ev=np.linalg.eigvalsh(I);assert np.all(ev>0) and ev[-1] <= ev[:-1].sum()+1e-10
 checks.append(path.name+': mesh paths and physically admissible inertia checked')
# The wood + metal inserts occupy one handle envelope; no double-counted bulk.
outer=tm.load(p/'meshes/handle_collision.stl')
handle_sum=sum(parts[n].volume for n in ['handle_wood','hidden_tang','rivet'])
assert abs(handle_sum-outer.volume)/outer.volume < 1e-4
checks.append('Handle wood + tang + rivet volume matches outer envelope to <0.01%')
scene=tm.load(p/'nakiri_visual.glb',force='scene')
assert len(scene.geometry)==5 and abs(scene.bounds[1,0]-.32)<1e-6
# Same shape and all other parts fixed: changing blade thickness alone.
base=parts['blade'];base_mass=d['components']['blade']['mass_kg'];total=d['density_estimate']['total_mass_kg']
x=base.vertices[:,0]*1000;z=base.vertices[:,2]*1000
# Curve sampled identically to generator.
t=np.linspace(0,1,90)[:,None];ps=np.array([[180,0],[120,-1.2],[45,.6],[0,3]])
edge=(1-t)**3*ps[0]+3*(1-t)**2*t*ps[1]+3*(1-t)*t*t*ps[2]+t**3*ps[3];edge[:,1]-=edge[:,1].min()
e=np.interp(np.minimum(x,180),edge[::-1,0],edge[::-1,1]);transition_z=d['assumptions']['transition_z_asset_mm'];f=np.clip((z-e)/(transition_z-e),0,1);edge_half=d['user_measurements']['blade_edge_thickness_mm']/2;spine_half=d['user_measurements']['blade_spine_thickness_mm']/2;h=edge_half+(spine_half-edge_half)*f
rows=[]
for thickness in [2.4,2.7,3.0]:
 m=base.copy();m.vertices[:,1]*=(edge_half+(thickness/2-edge_half)*f)/h
 rows.append({'blade_spine_mm':thickness,'total_g':float((total-base_mass+m.volume*7800)*1000)})
result={'checks':checks,'blade_thickness_sensitivity':rows,'not_tested':['independent confirmation of user measurements','robot mounting','simulator contact','GPU batch use','real robot deployment']}
(p/'asset_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

# Verify recovered blade thickness against the defined cross-section law.
actual_half=np.abs(base.vertices[:,1])*1000
assert np.max(actual_half-h)<2e-5  # Wall-tessellation vertices may be inside the thickness envelope.
edge_mask=np.abs(z-e)<2e-5
edge_thickness=2*actual_half[edge_mask].max()
assert abs(2*actual_half.max()-2.7)<2e-5
assert abs(edge_thickness-.5)<2e-5
result['measured_thickness_geometry_check']={'spine_mm':float(2*actual_half.max()),'edge_mm':float(edge_thickness),'max_half_thickness_envelope_excess_mm':float(np.max(actual_half-h))}
(p/'asset_checks.json').write_text(json.dumps(result,indent=2))
print(result['measured_thickness_geometry_check'])

# Direct mesh section check at mid-blade: detect the earlier narrow bevel error.
section_rows=[]
for height in [0.,8.,16.,24.,32.,40.,48.]:
    xpos=90.;edge_here=float(np.interp(xpos,edge[::-1,0],edge[::-1,1]));zval=edge_here+height
    if height==0:zval+=1e-4
    segments=tm.intersections.mesh_plane(base,[0,0,1],[0,0,zval/1000])
    ys=[]
    for seg in segments:
        xx=seg[:,0]*1000
        if min(xx)-1e-8<=xpos<=max(xx)+1e-8 and abs(xx[1]-xx[0])>1e-8:
            a=(xpos-xx[0])/(xx[1]-xx[0]);ys.append((seg[0,1]+a*(seg[1,1]-seg[0,1]))*1000)
    measured=max(ys)-min(ys)
    expected=.5+2.2*np.clip((zval-edge_here)/(transition_z-edge_here),0,1)
    assert abs(measured-expected)<.003,(height,measured,expected)
    section_rows.append({'height_above_local_edge_mm':height,'mesh_thickness_mm':measured,'expected_mm':float(expected)})
result['midblade_cross_section']=section_rows
(p/'asset_checks.json').write_text(json.dumps(result,indent=2))
print(json.dumps(section_rows,indent=2))

# Check user-measured handle dimensions in exported collision mesh (metres).
v=outer.vertices*1000
assert abs(np.ptp(v[:,0])-108)<.001
sections={}
for name,xpos,expected in [('metal_join',212,[17.5,22]),('body',302,[23,28])]:
 ring=v[np.abs(v[:,0]-xpos)<.001]
 actual=np.ptp(ring[:,1:],axis=0)
 assert np.allclose(actual,expected,atol=.001),(name,actual)
 sections[name]={'thickness_height_mm':actual.tolist()}
result['handle_measurement_checks']={'length_mm':float(np.ptp(v[:,0])),'sections':sections}
(p/'asset_checks.json').write_text(json.dumps(result,indent=2))
print(result['handle_measurement_checks'])
