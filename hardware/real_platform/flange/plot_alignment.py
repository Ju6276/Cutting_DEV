from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
p=Path(__file__).parent;d=json.loads((p/'alignment.json').read_text())
fig,axs=plt.subplots(1,3,figsize=(15,5.5),facecolor='white')
sets=[('UR10e interface\n4 holes + dowel at -Y',d['ur_screw_centers_mm'],25,[0,-25],3.25),('ATI mounting interface\n6 holes + dowel at +X',d['ati_mount_screw_centers_mm'],19.62,[19.622,0],1.75),('Existing holder / ATI tool side\nretained +90 deg holder clocking',d['existing_holder_centers_in_ati_frame_mm'],14.1,None,1.5)]
angles=[[45,135,225,315],[50,70,170,190,290,310],[40,80,160,200,280,320]]
for i,(ax,(title,holes,r,pin,hr)) in enumerate(zip(axs,sets)):
 ax.set_title(title,fontsize=12,pad=14);ax.set_aspect('equal');ax.set_xlim(-34,34);ax.set_ylim(-34,34);ax.set_xlabel('X [mm]');ax.set_ylabel('Y [mm]');ax.grid(alpha=.18)
 ax.add_patch(Circle((0,0),r,fill=False,color='#aaa',linestyle='--',linewidth=.8))
 for xy in holes:ax.add_patch(Circle(xy,hr,fill=False,color='#225d8a',linewidth=1.6))
 a=np.radians(angles[i]);ax.scatter(r*np.cos(a),r*np.sin(a),s=22,marker='+',color='#14815b',label='nominal mating centres')
 if pin:
  ax.scatter(*pin,color='#c67a13',s=55,zorder=3);ax.annotate('dowel',pin,xytext=(pin[0]+3,pin[1]-5),color='#98590b')
 ax.axhline(0,color='#ddd',lw=.8);ax.axvline(0,color='#ddd',lw=.8)
 if i==2:
  ax.annotate('',(0,30),(0,0),arrowprops=dict(arrowstyle='->',color='#14815b',lw=2));ax.text(2,27,'ATI +Y\nforward reference',fontsize=9,color='#14815b')
  ax.annotate('',(-30,0),(0,0),arrowprops=dict(arrowstyle='->',color='#a94f6a',lw=2));ax.text(-31,5,'current knife\nATI -X',fontsize=9,color='#a94f6a')
fig.suptitle('UR_10.stl: mounting-centre alignment (nominal geometry, not machining tolerances)',fontsize=14,y=.98)
fig.text(.05,.025,'Blue: supplied holes    Green crosses: mating-hole nominal centres    Orange: supplied dowels\nOld holder is retained; forward-pointing knife needs the future holder redesign.',fontsize=10,color='#444')
fig.tight_layout(rect=[0,.17,1,.91]);fig.savefig(p/'alignment.png',dpi=180)
