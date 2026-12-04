"""Extract only added STEP solids and move the camera stand to the opposite rail.
Run with system Python + FreeCAD. STEP coordinates are millimetres.
"""
from pathlib import Path
import argparse, gzip, hashlib, json, sys
sys.path.append('/usr/lib/freecad/lib')
import FreeCAD as App
import Part

ROOT=Path(__file__).resolve().parents[1]

def summary(shape):
    b=shape.BoundBox
    return {'min_mm':[b.XMin,b.YMin,b.ZMin],
            'max_mm':[b.XMax,b.YMax,b.ZMax],
            'center_mm':list(shape.CenterOfMass),'volume_mm3':shape.Volume}

def extract(source, output):
    before=Part.read(str(ROOT/'cad/platform.stp'))
    after=Part.read(str(source))
    old=[summary(s) for s in before.Solids]
    new=[summary(s) for s in after.Solids]
    matches={}
    for i,a in enumerate(new):
        matches[i]=[j for j,b in enumerate(old)
            if abs(a['volume_mm3']-b['volume_mm3'])<.05
            and max(abs(x-y) for x,y in zip(a['center_mm'],b['center_mm']))<.01
            and max(abs(x-y) for key in ['min_mm','max_mm']
                    for x,y in zip(a[key],b[key]))<.01]
    retained=[i for i,v in matches.items() if v]
    assert len(retained)==len(old)==19
    assert sorted(j for v in matches.values() for j in v)==list(range(19))
    added=[i for i,v in matches.items() if not v]
    assert len(added)==7, 'Changed source assembly requires a new extraction review'
    origin=[532.078475736152,522.5,57.421524263848]
    # Opposite end of the aluminium frame, not the offset wood-panel centre.
    left=min(old[i]['min_mm'][0] for i in [0,2])
    right=max(old[i]['max_mm'][0] for i in [0,2])
    centre=[(left+right)/2,origin[1],0]
    transform=App.Placement(App.Vector(2*centre[0]-origin[0],
                                      2*centre[1]-origin[1],-origin[2]),
                            App.Rotation(App.Vector(0,0,1),180))
    roles=['lower_attachment_near','lower_attachment_far',
           'upright_near','upright_far','upper_arm_near','upper_arm_far','crossbar']
    output.mkdir(parents=True,exist_ok=True)
    meshes=[];parts=[];placed=[]
    for i,role in zip(added,roles):
        shape=after.Solids[i].copy()
        shape.Placement=transform.multiply(shape.Placement)
        vertices,faces=shape.tessellate(.35)
        meshes.append({'id':i,'role':role,'vertices':[[p.x/1000,p.y/1000,p.z/1000] for p in vertices],
                       'faces':faces})
        parts.append({'id':i,'role':role,'source':new[i],
                      'placed':summary(shape)})
        placed.append(shape)
    Part.makeCompound(placed).exportStep(str(output/'support_positioned.stp'))
    (output/'meshes.json.gz').write_bytes(gzip.compress(json.dumps(meshes).encode(),mtime=0))
    report={'source_file':'../cad/'+source.name,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'unchanged_platform_solids':len(retained),'added_support_solids':len(added),
            'source_to_world_mm':{'rotation':[-1,-1,1],
                'translation':list(transform.Base)},
            'frame_centre_cad_mm':centre,'table_origin_cad_mm':origin,
            'world_convention':'tabletop centre XY, tabletop top Z=0, robot side -X, stand side +X',
            'material':'same aluminium appearance and fixed-profile collision properties as table frame',
            'camera_added':False,'parts':parts}
    (output/'placement.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='parts'},indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'cad/platform_with_camera_support.stp')
    p.add_argument('--output',type=Path,default=ROOT/'camera_support')
    args=p.parse_args();extract(args.source,args.output)
