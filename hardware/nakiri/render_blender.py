import bpy, json, math
from pathlib import Path
from mathutils import Vector
p=Path(__file__).parent
bpy.ops.object.select_all(action='SELECT');bpy.ops.object.delete(use_global=False)
def material(name,col,metal,rough):
 m=bpy.data.materials.new(name);m.use_nodes=True
 bs=m.node_tree.nodes.get('Principled BSDF');bs.inputs['Base Color'].default_value=(*col,1);bs.inputs['Metallic'].default_value=metal;bs.inputs['Roughness'].default_value=rough
 return m
steel=material('Stainless steel — illustrative',(.65,.68,.71),1,.3)
bolster=material('Polished metal',(.7,.72,.74),1,.23)
wood=material('Black Pakkawood — illustrative',(.022,.025,.028),0,.32)
# Subtle procedural bands are appearance only, not physical laminated layers.
nt=steel.node_tree;n=nt.nodes.new('ShaderNodeTexWave');n.wave_type='BANDS';n.bands_direction='Z';n.inputs['Scale'].default_value=18;n.inputs['Distortion'].default_value=2.3;n.inputs['Detail Scale'].default_value=1.2
r=nt.nodes.new('ShaderNodeValToRGB');r.color_ramp.elements[0].color=(.53,.56,.59,1);r.color_ramp.elements[1].color=(.66,.69,.72,1);nt.links.new(n.outputs['Fac'],r.inputs[0]);nt.links.new(r.outputs[0],nt.nodes.get('Principled BSDF').inputs['Base Color'])
for name,data in json.loads((p/'mesh_data.json').read_text()).items():
 mesh=bpy.data.meshes.new(name);mesh.from_pydata(data['vertices'],[],data['faces']);mesh.update()
 ob=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(ob)
 ob.data.materials.append(wood if name=='handle_wood' else steel if name=='blade' else bolster)
 if name in ['bolster','handle_wood','rivet']:
  for f in mesh.polygons:f.use_smooth=True
  if hasattr(mesh,'use_auto_smooth'):mesh.use_auto_smooth=True
# Studio plane for shadows, not part of exported collision asset.
bpy.ops.mesh.primitive_plane_add(size=200,location=(.16,0,-.008));ground=bpy.context.object;ground.name='Studio backdrop — not robot table';ground.data.materials.append(material('Backdrop',(.78,.8,.82),0,.8))
def area(name,loc,power,size):
 d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;o=bpy.data.objects.new(name,d);bpy.context.collection.objects.link(o);o.location=loc;o.rotation_euler=(Vector((.16,0,.02))-o.location).to_track_quat('-Z','Y').to_euler()
area('Large softbox',(.10,-.18,.38),.35,.4);area('Rim',(.20,.25,.3),.45,.3);area('Front fill',(.34,-.3,.08),.1,.25)
scene=bpy.context.scene;scene.world.use_nodes=True;scene.world.node_tree.nodes['Background'].inputs[0].default_value=(.8,.83,.87,1);scene.world.node_tree.nodes['Background'].inputs[1].default_value=.35
camdata=bpy.data.cameras.new('Camera');cam=bpy.data.objects.new('Camera',camdata);bpy.context.collection.objects.link(cam);scene.camera=cam;camdata.type='ORTHO';camdata.ortho_scale=.37
cam.location=(.255,-.38,.21);cam.rotation_euler=(Vector((.16,0,.029))-cam.location).to_track_quat('-Z','Y').to_euler()
scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=64;scene.cycles.use_denoising=False
scene.render.threads_mode='FIXED';scene.render.threads=4
scene.render.resolution_x=1800;scene.render.resolution_y=950;scene.render.resolution_percentage=100
scene.view_settings.view_transform='Filmic';scene.view_settings.look='Medium High Contrast';scene.view_settings.exposure=0;scene.view_settings.gamma=1
scene.render.image_settings.file_format='PNG';scene.render.filepath=str(p/'preview_studio.png')
bpy.ops.wm.save_as_mainfile(filepath=str(p/'nakiri_studio.blend'));bpy.ops.render.render(write_still=True)
cam.location=(.16,-.4,.036);cam.rotation_euler=(Vector((.16,0,.03))-cam.location).to_track_quat('-Z','Y').to_euler();scene.render.filepath=str(p/'preview_side.png');bpy.ops.render.render(write_still=True)
