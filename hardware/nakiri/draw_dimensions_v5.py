from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, FancyArrowPatch, Polygon, Circle
from matplotlib.font_manager import FontProperties
out=Path(__file__).parent
import os
candidates=[os.environ.get('NAKIRI_FONT',''),'/System/Library/Fonts/STHeiti Light.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
font_path=next((x for x in candidates if x and Path(x).is_file()),None)
if font_path is None:
 raise RuntimeError('Install a Chinese font or set NAKIRI_FONT to its path.')
font=FontProperties(fname=font_path)
plt.rcParams['svg.fonttype']='none'
blue='#225d8a'; orange='#ac651b'; ink='#253542'; grey='#77838a'
fig=plt.figure(figsize=(15,8.3),facecolor='white')
def txt(ax,x,y,s,size=12,color=ink,**kw):
 return ax.text(x,y,s,fontproperties=font,fontsize=size,color=color,**kw)
fig.text(.055,.94,'FJÄLLRÖDING 菜切刀 · 手柄实测更新 · 2026-11-30',fontproperties=font,fontsize=24,color=ink)
fig.text(.055,.895,'零倾角安装：刀面竖直、刀背水平；质量按用户提供值 0.31 kg',fontproperties=font,fontsize=13,color=grey)
ax=fig.add_axes([.05,.36,.91,.49]); ax.set_aspect('equal');ax.set_xlim(-26,347);ax.set_ylim(-32,87);ax.axis('off')
# Continuous metal silhouette, traced approximately from the product photograph.
# The curved bright/dark shoulder boundary is internal, not a cutout.
verts=[(0,3),(4,52),
       (65,51.5),(160,51.5),(191.5,52.5),
       (199,53),(207,54),(212,54),
       (212,32),
       (198,32),(189,31),(184,28),
       (180,25.5),(180,21),(180,17),
       (180,0),
       (120,-1.2),(45,.6),(0,3),(0,3)]
codes=[MPath.MOVETO,MPath.LINETO]+[MPath.CURVE4]*6+[MPath.LINETO]+[MPath.CURVE4]*6+[MPath.LINETO]+[MPath.CURVE4]*3+[MPath.CLOSEPOLY]
blade=PathPatch(MPath(verts,codes),facecolor='#dde2e5',edgecolor='#67757e',lw=1.2);ax.add_patch(blade)
import numpy as np
for h in np.linspace(7,44,9):
 x=np.linspace(0,192,240); y=h+.7*np.sin(x/19+h)
 line,=ax.plot(x,y,color='#b9c1c6',lw=.55,alpha=.65);line.set_clip_path(blade)
# A rounded internal shoulder, flowing into a short metal bolster.
shoulder=MPath([(191.5,52.5),(199,53),(207,54),(212,54),
                (212,32),(199,32),(189,31),(184,28),
                (193,31),(201.5,35),(202.5,42),
                (204,48),(199,52),(191.5,52.5),(191.5,52.5)],
               [MPath.MOVETO]+[MPath.CURVE4]*3+[MPath.LINETO]+[MPath.CURVE4]*9+[MPath.CLOSEPOLY])
patch=PathPatch(shoulder,facecolor='#c7cfd4',edgecolor='none');ax.add_patch(patch)
for h in [34,50]:
 line,=ax.plot([202,212],[h,h+.4],color='#f2f4f5',lw=1.8,alpha=.8);line.set_clip_path(patch)
# Side silhouette matches the measured-section loft used by the 3D asset.
xs=np.array([212,217,227,242,262,282,302,317,319,320.])
major=np.array([22,22.5,23.5,25,26.5,27.5,28,28,27.5,26.])
center=np.array([43,43,43.2,43.5,43.8,44,44.1,44,44,44])
outline=np.vstack([np.column_stack([xs,center-major/2]),np.column_stack([xs[::-1],(center+major/2)[::-1]])])
ax.add_patch(Polygon(outline,closed=True,facecolor='#303439',edgecolor='#1d252c',lw=1.1))
ax.add_patch(Circle((235,44),5,facecolor='#d1d6d9',edgecolor='#8e979e',lw=.8))
def hdim(x1,x2,y,label,color):
 for x in [x1,x2]:ax.plot([x,x],[y-3,y+3],color=color,lw=.9)
 ax.annotate('',(x1,y),(x2,y),arrowprops=dict(arrowstyle='<->',color=color,lw=1))
 txt(ax,(x1+x2)/2,y+3,label,12,color,ha='center',va='bottom')
hdim(0,320,74,'总长 320 mm｜官网',blue)
hdim(0,180,-14,'刃长 180 mm｜官网',blue)
hdim(212,320,-14,'黑色手柄 ≈ 108 mm｜实测',blue)
ax.annotate('',(-12,0),(-12,52),arrowprops=dict(arrowstyle='<->',color=orange,lw=1))
for y in [0,52]: ax.plot([-15,-3],[y,y],color=orange,lw=.8)
txt(ax,-18,26,'约 52 mm',11,orange,rotation=90,ha='center',va='center')
ax.plot([0,212],[32,32],color=orange,lw=1.2,ls=(0,(5,3)))
txt(ax,90,42,'上部：恒定厚度 2.7 mm',11,blue,ha='center')
txt(ax,90,34,'刀柄前端下沿延长线',10,orange,ha='center',va='bottom')
txt(ax,90,16,'下部：由 2.7 mm 逐渐减至刀口 0.5 mm',10,ink,ha='center')
txt(ax,265,17,'接缝 22 × 17.5；较粗处 28 × 23',10,grey,ha='center')
txt(ax,0,-29,'侧视图 · 尺寸单位 mm；轮廓不是扫描或制造图纸',11,grey)
# Lower area: end view and explicit provenance.
b=fig.add_axes([.055,.065,.26,.26]);b.set_xlim(-24,24);b.set_ylim(-8,67);b.set_aspect('equal');b.axis('off')
# Lateral scale is exaggerated 5x so measured thickness can be read.
k=5.;sp=2.7*k/2;ed=.5*k/2
b.add_patch(Polygon([(-sp,52),(sp,52),(sp,32),(ed,0),(-ed,0),(-sp,32)],closed=True,facecolor='#b7c3cc',edgecolor=ink,lw=1))
b.plot([0,0],[-1,55],color=blue,lw=.7,ls=':')
b.plot([-12,12],[32,32],color=orange,lw=1,ls='--')
for y,half,label in [(58,sp,'刀背 ≈ 2.7 mm'),(-4,ed,'刀口 ≈ 0.5 mm')]:
 b.annotate('',(-half,y),(half,y),arrowprops=dict(arrowstyle='<->',color=blue,lw=1))
 txt(b,0,y+3 if y>0 else y-3,label,11,blue,ha='center',va='bottom' if y>0 else 'top')
b.annotate('',(17,9),(17,42),arrowprops=dict(arrowstyle='->',color=blue,lw=2))
txt(b,20,27,'竖直下压',10,blue,rotation=90,va='center')
txt(b,-23,29,'截面示意',11,ink,rotation=90,va='center')
fig.text(.055,.025,'厚度方向放大 5 倍；橙线与侧视图分界对应',fontproperties=font,fontsize=10,color=grey)
# Actual-scale elliptical handle sections, independent of the enlarged blade section.
from matplotlib.patches import Ellipse
c=fig.add_axes([.34,.085,.30,.25]);c.set_aspect('equal');c.set_xlim(-24,62);c.set_ylim(-21,25);c.axis('off')
for x,w,h,label in [(0,17.5,22,'金属接缝处'),(39,23,28,'手柄较粗处')]:
 c.add_patch(Ellipse((x,0),w,h,facecolor='#303439',edgecolor=ink))
 txt(c,x,18,label,11,ink,ha='center')
 txt(c,x,-19,f'{h:g} × {w:g} mm',11,blue,ha='center')
fig.text(.66,.29,'实测与建模说明',fontproperties=font,fontsize=14,color=ink)
for y,text in [(.245,'黑色柄长 108 mm；截面尺寸均为用户约测'),(.20,'长径按侧视高度，短径按刀柄厚度'),(.155,'两截面之间平滑过渡；端部轮廓为近似'),(.11,'刀片分界仍在柄前下沿延长线（约 32 mm）'),(.065,'刀片下部线性渐薄；内部刀茎仍为估算')]:
 fig.text(.66,y,text,fontproperties=font,fontsize=10,color=grey)
fig.savefig(out/'nakiri_dimensions_v5.png',dpi=170)
fig.savefig(out/'nakiri_dimensions_v5.svg')
fig.savefig(out/'nakiri_dimensions_v5.pdf')
print(out/'nakiri_dimensions_v5.png')
