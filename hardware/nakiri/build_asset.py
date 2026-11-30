from pathlib import Path
import json, math, hashlib
import numpy as np
import trimesh as tm
from shapely.geometry import Polygon, box
from PIL import Image
OUT=Path(__file__).parent
(OUT/'meshes').mkdir(exist_ok=True)
STEEL=7800.;WOOD=1300.
SPINE_MM=2.7;EDGE_MM=.5;HANDLE_LOWER_LINE_MM=32.  # User-specified transition datum; height from photo-approximate handle outline.

def bez(p,n=25):
 p=np.array(p,float); t=np.linspace(0,1,n)[:,None]
 return (1-t)**3*p[0]+3*(1-t)**2*t*p[1]+3*(1-t)*t*t*p[2]+t**3*p[3]
contour=[(0,3),(4,52)]
for ps in [[(4,52),(65,51.5),(160,51.5),(191.5,52.5)],[(191.5,52.5),(199,53),(207,54),(212,54)]]:contour.extend(bez(ps)[1:])
contour.append((212,32))
for ps in [[(212,32),(198,32),(189,31),(184,28)],[(184,28),(180,25.5),(180,21),(180,17)]]:contour.extend(bez(ps)[1:])
contour.append((180,0))
edge=bez([(180,0),(120,-1.2),(45,.6),(0,3)],90)
contour.extend(edge[1:]); contour=np.array(contour)
ZSHIFT=-float(edge[:,1].min());contour[:,1]+=ZSHIFT;edge[:,1]+=ZSHIFT
poly=Polygon(contour).intersection(box(-1,-5,191.5,70))
assert poly.is_valid
blade=tm.creation.extrude_polygon(poly,2.,engine='earcut')
v,f=blade.vertices,blade.faces
for _ in range(3): v,f=tm.remesh.subdivide(v,f)
blade=tm.Trimesh(v,f,process=True)
# Insert the transition line in the surface topology before changing thickness.
transition_z=HANDLE_LOWER_LINE_MM+ZSHIFT
upper=blade.slice_plane([0,transition_z,0],[0,1,0],cap=False)
lower=blade.slice_plane([0,transition_z,0],[0,-1,0],cap=False)
blade=tm.util.concatenate([upper,lower]);blade.merge_vertices();blade.remove_unreferenced_vertices();blade.fix_normals()
assert blade.is_volume
v=blade.vertices.copy(); x=v[:,0]; z=v[:,1]
edge_z=np.interp(np.minimum(x,180),edge[::-1,0],edge[::-1,1])
half=EDGE_MM/2+(SPINE_MM-EDGE_MM)/2*np.clip((z-edge_z)/(transition_z-edge_z),0,1)
blade.vertices=np.column_stack([x,(v[:,2]-1)*half,z]);blade.fix_normals()
assert blade.is_volume
# Rounded bolster loft: profile follows the approved silhouette; unseen depth is assumed.
boundary=np.array(poly.exterior.coords)
right=boundary[np.abs(boundary[:,0]-191.5)<1e-5,1]; zlo=right.min();zhi=right.max()
def loft(xs, ry, lo, hi, rectangular_start=False,n=64):
 th=np.arange(n)*2*np.pi/n; verts=[]
 for i,x in enumerate(xs):
  c=np.cos(th);s=np.sin(th)
  if rectangular_start:
   a=min(1,(x-xs[0])/12);norm=np.maximum(np.abs(c),np.abs(s))
   c=c*((1-a)/norm+a);s=s*((1-a)/norm+a)
  verts.extend(np.column_stack([np.full(n,x),ry[i]*c,(lo[i]+hi[i])/2+(hi[i]-lo[i])/2*s]))
 faces=[]
 for j in range(len(xs)-1):
  for k in range(n):
   a=j*n+k;b=j*n+(k+1)%n;c=b+n;d=a+n
   faces.extend([[a,b,c],[a,c,d]])
 for j in [0,len(xs)-1]:
  idx=len(verts);verts.append([xs[j],0,(lo[j]+hi[j])/2])
  for k in range(n):faces.append([idx,j*n+k,j*n+(k+1)%n])
 m=tm.Trimesh(verts,faces,process=True);m.fix_normals();assert m.is_volume;return m
xs=np.linspace(191.5,212,18);t=(xs-191.5)/20.5
bolster=loft(xs,SPINE_MM/2+(8.75-SPINE_MM/2)*(3*t*t-2*t*t*t),zlo+(32+ZSHIFT-zlo)*t,zhi+(54+ZSHIFT-zhi)*t,True)
# User measured black grip: length 108 mm, front ellipse 22 x 17.5,
# broad body ellipse 28 x 23. Position of maximum width/centerline is photo-based.
xs=np.array([212,217,227,242,262,282,302,317,319,320.])
major=np.array([22,22.5,23.5,25,26.5,27.5,28,28,27.5,26.])
minor=np.array([17.5,18,19,20.5,21.8,22.6,23,23,22.5,21.5])
center=np.array([43,43,43.2,43.5,43.8,44,44.1,44,44,44])+ZSHIFT
lo=center-major/2; hi=center+major/2; ry=minor/2
handle_outer=loft(xs,ry,lo,hi)
tang=tm.creation.box(extents=[85,3,14]);tang.apply_translation([254.5,0,43+ZSHIFT])
rivet=tm.creation.cylinder(radius=5,height=30,sections=48)
# Cylinder axis becomes +y; center at the visible rivet.
T=tm.transformations.rotation_matrix(np.pi/2,[1,0,0]);T[:3,3]=[235,0,44+ZSHIFT];rivet.apply_transform(T)
rivet_cutter=rivet.copy()
rivet=tm.boolean.intersection([rivet,handle_outer],engine='manifold')
wood=tm.boolean.difference([handle_outer,tang,rivet_cutter],engine='manifold')
tang=tm.boolean.difference([tang,rivet_cutter],engine='manifold')
# Remove sub-micron Boolean slivers before single-precision STL export.
# Bounded geometric change: less than 0.001 mm, using manifold-preserving simplification.
import manifold3d

def clean_boolean(m):
    a=manifold3d.Manifold(manifold3d.Mesh(np.asarray(m.vertices,dtype=np.float32),np.asarray(m.faces,dtype=np.uint32)))
    b=a.simplify(.001).to_mesh()
    result=tm.Trimesh(np.asarray(b.vert_properties)[:,:3],np.asarray(b.tri_verts),process=False)
    assert result.is_volume
    return result
wood=clean_boolean(wood);tang=clean_boolean(tang);rivet=clean_boolean(rivet)
parts={'blade':blade,'bolster':bolster,'handle_wood':wood,'hidden_tang':tang,'rivet':rivet}
# Texture is purely visual, not 67 explicitly simulated layers.
N=512; u,v=np.meshgrid(np.linspace(0,1,N),np.linspace(0,1,N)); wave=np.sin(2*np.pi*(27*v+.45*np.sin(8*u)+.2*np.sin(19*u+4*v)))
gray=195+9*wave;steel_img=Image.fromarray(np.uint8(np.stack([gray,gray+3,gray+5],axis=-1)))
woodg=28+3*np.sin(2*np.pi*(32*v+.16*np.sin(11*u)))
wood_img=Image.fromarray(np.uint8(np.stack([woodg,woodg+2,woodg+3],axis=-1)))
steel_img.save(OUT/'meshes/damascus_illustrative.png');wood_img.save(OUT/'meshes/wood_illustrative.png')
scene=tm.Scene();report={}
for name,m in parts.items():
 assert m.is_volume and np.isfinite(m.vertices).all(),name
 m.apply_scale(.001)
 rho=WOOD if name=='handle_wood' else STEEL;m.density=rho
 prop=m.mass_properties
 report[name]={'density_kg_m3':rho,'volume_m3':float(m.volume),'mass_kg':float(m.mass),'center_of_mass_m':m.center_mass.tolist(),'inertia_about_component_com_kg_m2':m.moment_inertia.tolist(),'watertight':bool(m.is_watertight),'winding_consistent':bool(m.is_winding_consistent),'faces':len(m.faces)}
 m.export(OUT/'meshes'/f'{name}.stl')
 uv=np.column_stack([m.vertices[:,0]/.32,m.vertices[:,2]/.06])
 mat=tm.visual.material.PBRMaterial(name=name,baseColorFactor=[255,255,255,255],baseColorTexture=wood_img if name=='handle_wood' else steel_img,metallicFactor=0 if name=='handle_wood' else 1,roughnessFactor=.43 if name=='handle_wood' else .3)
 if name in ['bolster','rivet','hidden_tang']:mat.baseColorTexture=None;mat.baseColorFactor=[190,195,201,255]
 m.visual=tm.visual.TextureVisuals(uv=uv,material=mat)
 scene.add_geometry(m,geom_name=name,node_name=name)
 scene_part=tm.Scene(m)
 # Export each part as OBJ, with its own MTL and referenced textures.
 m.export(OUT/'meshes'/f'{name}.obj',mtl_name=f'{name}.mtl',include_texture=True)
scene.export(OUT/'nakiri_visual.glb')
# Separate collision parts: exact concave blade, rounded bolster, intact outer handle.
for name,m in [('blade_collision',blade.copy()),('bolster_collision',bolster.copy()),('handle_collision',handle_outer.copy())]:
 if name=='handle_collision':m.apply_scale(.001)
 m.export(OUT/'meshes'/f'{name}.stl')
mass=sum(r['mass_kg'] for r in report.values());com=sum(r['mass_kg']*np.array(r['center_of_mass_m']) for r in report.values())/mass
I=np.zeros((3,3))
for r in report.values():
 d=np.array(r['center_of_mass_m'])-com
 I+=np.array(r['inertia_about_component_com_kg_m2'])+r['mass_kg']*(np.dot(d,d)*np.eye(3)-np.outer(d,d))
assert (np.linalg.eigvalsh(I)>0).all()
meta={'asset_version':'measured_handle_v4','units':'metres, kilograms','frame':{'origin':'front-most blade point in x; blade mid-plane y=0; lowest nominal edge z=0','x':'front toward handle butt','y':'blade thickness direction','z':'up from cutting board; downstroke is -z','no_robot_mount_transform_defined':True},'components':report,'density_estimate':{'total_mass_kg':mass,'center_of_mass_m':com.tolist(),'inertia_about_com_kg_m2':I.tolist()},'user_specified_mass':{'mass_kg':.31,'source':'user-provided, not independently weighed','inertia_if_uniformly_scaled_kg_m2':(I*.31/mass).tolist(),'warning':'Scaling mass and inertia uniformly does not establish actual internal mass distribution.'},'assumptions':{'blade_height_mm':52,'transition_height_from_photo_handle_mm':HANDLE_LOWER_LINE_MM,'transition_z_asset_mm':transition_z,'handle_centerline_and_maximum_section_position':'photo-based; maximum section represented near butt, not independently located','hidden_tang_mm':[85,3,14],'tang_construction_not_observed':True,'surface_patterns_illustrative':True,'rigid_body_model':True},'sources':{'geometry':'https://www.ikea.com/de/de/p/fjaellroeding-nakiri-messer-damaszener-stahl-schwarz-20631465/','wood_density':'https://nunezhandles.com/en/pressed-wood/','steel_density_proxy_not_exact_knife_grade':'https://www.uddeholm.com/app/uploads/sites/242/2024/05/Tech-Uddeholm-Stavax-ESR-EN.pdf'}}
meta['user_measurements']={'date':'2026-11-30','black_handle_length_mm':108,'handle_body_major_minor_mm':[28,23],'handle_metal_join_major_minor_mm':[22,17.5],'ellipse_orientation':'major axis vertical in blade plane; minor axis thickness direction','blade_spine_thickness_mm':SPINE_MM,'blade_edge_thickness_mm':EDGE_MM,'precision':'approximate user measurement; no uncertainty supplied','blade_curvature':'slight curvature reported, magnitude not measured','taper_boundary':'extension of lower handle edge, clarified by user; not a 10 mm bevel'}
meta['assumptions']['curvature_profile']='Existing photo-based side outline retained; no measured radius or blade-face convexity profile'
meta['assumptions']['thickness_profile']='Above the extended lower edge at the handle front: constant 2.7 mm; below it: linear taper down to 0.5 mm at the curved cutting edge. Boundary rule user-confirmed; exact height and detailed grind curvature not measured.'
# Density-only range: fixed geometry, not full geometric uncertainty.
steel_vol=sum(r['volume_m3'] for n,r in report.items() if n!='handle_wood');wood_vol=report['handle_wood']['volume_m3']
meta['fixed_geometry_density_range_kg']=[steel_vol*7700+wood_vol*1250,steel_vol*8100+wood_vol*1350]
(OUT/'physical_properties.json').write_text(json.dumps(meta,indent=2))
def urdf(m,I,name):
 def vals(a):return ' '.join(f'{v:.10g}' for v in a)
 s=f'<?xml version="1.0"?>\n<robot name="ikea_nakiri_{name}">\n<link name="knife">\n<inertial><origin xyz="{vals(com)}"/><mass value="{m:.10g}"/><inertia ixx="{I[0,0]:.10g}" ixy="{I[0,1]:.10g}" ixz="{I[0,2]:.10g}" iyy="{I[1,1]:.10g}" iyz="{I[1,2]:.10g}" izz="{I[2,2]:.10g}"/></inertial>\n'
 for part in ['blade','bolster','handle_wood','rivet']:
  color='.1 .11 .12 1' if part=='handle_wood' else '.7 .73 .76 1'
  s+=f'<visual><geometry><mesh filename="meshes/{part}.stl"/></geometry><material name="{part}"><color rgba="{color}"/></material></visual>\n'
 for part in ['blade_collision','bolster_collision','handle_collision']:s+=f'<collision><geometry><mesh filename="meshes/{part}.stl"/></geometry></collision>\n'
 return s+'</link>\n</robot>\n'
(OUT/'knife_density_estimate.urdf').write_text(urdf(mass,I,'density_estimate'))
(OUT/'knife_user_mass_310g.urdf').write_text(urdf(.31,I*.31/mass,'user_mass'))
loaded=tm.load(OUT/'nakiri_visual.glb',force='scene')
assert len(loaded.geometry)==5
for f in (OUT/'meshes').glob('*.stl'):
 m=tm.load(f,force='mesh');assert m.is_watertight and m.is_volume,f
(OUT/'validation.json').write_text(json.dumps({'glb_parts':len(loaded.geometry),'glb_bounds_m':loaded.bounds.tolist(),'all_stl_watertight_positive_volume':True,'inertia_eigenvalues':np.linalg.eigvalsh(I).tolist(),'note':'Asset structure only; no physics-engine integration or contact validation.'},indent=2))
print(json.dumps({'mass_g':mass*1000,'com_mm':(com*1000).tolist(),'parts_g':{n:r['mass_kg']*1000 for n,r in report.items()},'bounds':loaded.bounds.tolist()},indent=2))

(OUT/'mesh_data.json').write_text(json.dumps({n:{'vertices':m.vertices.tolist(),'faces':m.faces.tolist()} for n,m in parts.items()}))
