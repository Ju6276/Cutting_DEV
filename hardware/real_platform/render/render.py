import bpy,json,math,gzip,argparse,sys
from pathlib import Path
from mathutils import Vector
p=Path(__file__).parent
parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
def load(name):return json.loads(gzip.decompress((p/(name+'.gz')).read_bytes()))
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
def mat(name,color,metal=0,rough=.45):
 m=bpy.data.materials.new(name);m.diffuse_color=(*color,1);m.use_nodes=True
 bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*color,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
 return m
def mesh(name,v,f,material,smooth=False):
 me=bpy.data.meshes.new(name);me.from_pydata(v,[],f);me.update();ob=bpy.data.objects.new(name,me);bpy.context.collection.objects.link(ob);me.materials.append(material)
 if smooth:
  for poly in me.polygons:poly.use_smooth=True
 return ob
wood=mat('Wood per user',(.48,.31,.17));al=mat('Aluminum frame',(.55,.60,.65),.65);wheel=mat('Caster',(.06,.07,.08));plate=mat('Metal mounting plate',(.34,.37,.40),.75)
for a in load('mesh_data.json'):
 vs=[((v[0]-532.078475736152)/1000,(v[1]-522.5)/1000,(v[2]-57.421524263848)/1000) for v in a['vertices_mm']]
 mesh('CAD_'+str(a['id']),vs,a['faces'],wood if a['id'] in [16,17] else wheel if a['id'] in [12,13,14,15] else al)
# The same extracted world-space meshes are used by the physical scene.
for a in json.loads(gzip.decompress((p.parent/'camera_support/meshes.json.gz').read_bytes())):
 mesh('Camera_support_'+str(a['id']),a['vertices'],a['faces'],al)
bpy.ops.mesh.primitive_cube_add(size=1,location=(-.47,0,-.0045));o=bpy.context.object;o.name='Confirmed_260x260x15_plate';o.dimensions=(.260,.260,.015);o.data.materials.append(plate)
robots=[]
for variant,filename in [('table','robot_meshes_real.json')]:
 group=[]
 for i,a in enumerate(load(filename)):
  color=a['color'];metal=.25;rough=.38
  if a['name'] in ['ikea_knife','ati_mini45_body']:color=[.63,.66,.69];metal=.8;rough=.26
  if a['name'] in ['user_ur_adapter','user_knife_holder']:color=[.12,.14,.16];metal=0;rough=.5
  ob=mesh(variant+'_'+a['name']+'_'+str(i),a['vertices'],a['faces'],mat(variant+'material'+str(i),color,metal,rough),True);ob.hide_render=(variant=='original');group.append(ob)
 robots.append(group)
food=load('food_mesh.json');mesh('Existing_cucumber_asset',food['vertices'],food['faces'],mat('Cucumber skin',(.075,.22,.025),0,.6),True)
s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.device='CPU';s.cycles.samples=64;s.cycles.use_denoising=False;s.render.threads_mode='FIXED';s.render.threads=4
s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs[0].default_value=(.85,.88,.92,1);s.world.node_tree.nodes['Background'].inputs[1].default_value=.55
for loc,power,size in [((1,-3,4),450,4),((-2,1,3),350,3),((2,3,2),250,3)]:
 bpy.ops.object.light_add(type='AREA',location=loc);o=bpy.context.object;o.data.energy=power;o.data.shape='DISK';o.data.size=size;o.rotation_euler=(Vector((0,0,.15))-o.location).to_track_quat('-Z','Y').to_euler()
bpy.ops.object.camera_add();c=bpy.context.object;c.data.type='ORTHO';s.camera=c
s.render.resolution_x=1700;s.render.resolution_y=1400;s.render.resolution_percentage=100;s.render.film_transparent=False;s.render.image_settings.file_format='PNG';s.view_settings.view_transform='Filmic';s.view_settings.look='Medium High Contrast';s.view_settings.exposure=0;s.view_settings.gamma=1

def render(name,pos,look,scale):
 c.location=pos;c.rotation_euler=(Vector(look)-c.location).to_track_quat('-Z','Y').to_euler();c.data.ortho_scale=scale;s.render.filepath=str(out/name);bpy.ops.render.render(write_still=True)
render('preview.png',(2.6,-3.6,2.3),(.18,0,.22),2.8)
render('side.png',(.18,-4,.24),(.18,0,.24),2.25)
render('top.png',(.12,0,4),(.12,0,0),2.2)
render('close.png',(1.5,-2.4,1.45),(-.15,0,.20),1.20)
config=json.loads((p.parent/'scene/config.json').read_text());s['q_initial_rad']=config['q_initial_rad'];s['base_yaw_rad']=config['base_yaw_rad']
bpy.ops.wm.save_as_mainfile(filepath=str(out/'real_platform.blend'))
