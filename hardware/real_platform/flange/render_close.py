import bpy,json,sys,argparse
from pathlib import Path
from mathutils import Vector
parser=argparse.ArgumentParser();parser.add_argument('--render-dir',type=Path,required=True);a=parser.parse_args(sys.argv[sys.argv.index('--')+1:]);p=a.render_dir.resolve()
bpy.ops.wm.open_mainfile(filepath=str(p/'real_platform.blend'))
f=json.loads((Path(__file__).parent/'render_frames.json').read_text());target=Vector(f['sensor_origin_world_m']);s=bpy.context.scene
s.camera.location=target+Vector((.35,-.52,.25));s.camera.rotation_euler=(target-s.camera.location).to_track_quat('-Z','Y').to_euler();s.camera.data.ortho_scale=.34
s.render.resolution_x=1500;s.render.resolution_y=1200;s.render.filepath=str(p/'flange_close.png');bpy.ops.render.render(write_still=True)
