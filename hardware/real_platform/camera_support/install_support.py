"""Install the extracted fixed camera stand; preserve robot, tool and keyframe."""
from pathlib import Path
import argparse, gzip, json, struct, xml.etree.ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]

def write_stl(path, vertices, faces):
    with path.open('wb') as f:
        f.write(b'Camera stand from user STEP; world coordinates in metres'.ljust(80,b'\0'))
        f.write(struct.pack('<I',len(faces)))
        for face in faces:
            tri=vertices[face];n=np.cross(tri[1]-tri[0],tri[2]-tri[0])
            n/=max(np.linalg.norm(n),1e-20)
            f.write(struct.pack('<12fH',*n,*tri.flatten(),0))

def install(scene):
    scene=Path(scene);root=ET.parse(scene/'scene.xml').getroot()
    asset=root.find('asset');world=root.find('worldbody')
    for node in list(asset):
        if node.get('name','').startswith('camera_support_'):asset.remove(node)
    for node in list(world):
        if node.get('name')=='camera_support':world.remove(node)
    data=json.loads(gzip.decompress((ROOT/'camera_support/meshes.json.gz').read_bytes()))
    # Use the same asset directory as the existing scene, including source rebuilds.
    meshdir=Path(asset.find('mesh').get('file')).parent
    (scene/meshdir).mkdir(parents=True,exist_ok=True)
    body=ET.SubElement(world,'body',name='camera_support')
    vals=lambda x:' '.join(format(float(v),'.17g') for v in x)
    for row in data:
        name='camera_support_'+str(row['id']);v=np.array(row['vertices']);f=np.array(row['faces'])
        write_stl(scene/meshdir/(name+'.stl'),v,f)
        ET.SubElement(asset,'mesh',name=name,file=str(meshdir/(name+'.stl')))
        ET.SubElement(body,'geom',name=name+'_visual',type='mesh',mesh=name,
                      contype='0',conaffinity='0',group='2',rgba='.55 .60 .65 1')
        lo,hi=v.min(0),v.max(0)
        ET.SubElement(body,'geom',name=name+'_collision',type='box',
                      pos=vals((lo+hi)/2),size=vals((hi-lo)/2),
                      friction='.2 .005 .0001',group='3',rgba='.55 .60 .65 0')
    ET.indent(root,space='  ')
    (scene/'scene.xml').write_text(ET.tostring(root,encoding='unicode')+'\n')
    p=scene/'config.json';config=json.loads(p.read_text())
    config['revision']='real_platform_camera_support_v3'
    config['status']='current-real-platform'
    config['default_for']='real_platform'
    config['camera_support']={'source':'conjunto completo (1).stp',
        'solid_count':7,'side':'opposite robot, +X','upper_arms':'outward, beyond tabletop +X edge',
        'collision':'one fixed conservative envelope per profile, not one box over the entire stand',
        'camera_installed':False}
    p.write_text(json.dumps(config,indent=2)+'\n')
    return config['camera_support']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scene',type=Path,default=ROOT/'scene')
    print(json.dumps(install(p.parse_args().scene),indent=2))
