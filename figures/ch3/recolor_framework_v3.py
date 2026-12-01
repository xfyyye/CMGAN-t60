#!/usr/bin/env python3
"""Recolour existing figure-1 raster ink at the same pixel coordinates.
No layout, typography, image size, opacity, or background fill is redrawn.
Run with the bundled Codex Python runtime. Requires Pillow and NumPy.
"""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
from PIL import Image

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,default=Path(__file__).with_name('proposed_multitask_framework_v2.png'))
parser.add_argument('--output',type=Path,default=Path(__file__).with_name('proposed_multitask_framework_v3.png'))
parser.add_argument('--report',type=Path,default=None)
args=parser.parse_args()
SOURCE=args.source.resolve()
TARGET=args.output.resolve()
TARGET.parent.mkdir(parents=True,exist_ok=True)
img=Image.open(SOURCE).convert('RGBA')
rgba=np.asarray(img).copy();rgb=rgba[:,:,:3].astype(np.float64)
luma=rgb@np.array([.2126,.7152,.0722])
# Actual opaque image: soft edges are already composited into RGB, not alpha.
# All sampled clean fills have luma >=231.8; 228 isolates ink including AA
# without selecting any clean fill pixels. Bright pixels remain byte-exact.
support=luma<228.0
# Find nearby unmarked background pixels of the same local field.  A 234
# floor prevents using a dark AA edge as the white-side background estimate.
background_seed=luma>=234.0
# Exact nearest qualifying pixel via distance-ordered offsets; avoids any
# optional scientific package or installation. Only ink coordinates need it.
ys,xs=np.where(support);height,width=support.shape
background=np.array(rgb,copy=True);unresolved=np.ones(len(ys),bool)
offsets=sorted(((dx*dx+dy*dy,dx,dy) for dy in range(-25,26) for dx in range(-25,26)))
for _,dx,dy in offsets:
 ids=np.flatnonzero(unresolved)
 if not len(ids):break
 yy=ys[ids]+dy;xx=xs[ids]+dx
 valid=(yy>=0)&(yy<height)&(xx>=0)&(xx<width)
 ids=ids[valid];yy=yy[valid];xx=xx[valid]
 take=background_seed[yy,xx];ids=ids[take];yy=yy[take];xx=xx[take]
 background[ys[ids],xs[ids]]=rgb[yy,xx];unresolved[ids]=False
assert not unresolved.any(),'No nearby light background for ink pixel' 
# Measured core medians, not invented design colours. For each pixel, fit
# C=alpha*ink+(1-alpha)*background to the five observed ink families.
cores=np.array([[23.,43.,60.],[94.,110.,130.],[28.,115.,203.],
                [32.,145.,81.],[206.,102.,17.]])
B=background[support];C=rgb[support]
best_error=np.full(len(C),np.inf);coverage=np.zeros(len(C));classes=np.zeros(len(C),np.uint8)
for k,F in enumerate(cores):
 vector=B-F
 alpha=np.clip(np.sum((B-C)*vector,1)/np.sum(vector*vector,1),0.,1.)
 fitted=B-alpha[:,None]*vector
 err=np.sum((fitted-C)**2,1)
 take=err<best_error
 best_error[take]=err[take];coverage[take]=alpha[take];classes[take]=k
# The source has mild texture even inside a nominal solid stroke. Pixels
# with >=90% estimated original ink coverage become exactly black; edges
# retain a continuous anti-alias ramp over the local original background.
coverage=np.clip(coverage/0.90,0.,1.)
new_rgb=np.clip(np.rint((1.-coverage[:,None])*B),0,255).astype(np.uint8)
result=rgba.copy();result[support,:3]=new_rgb
# Safe sample strips intentionally exclude type and the rounded borders.
fill_rects={'gray':[(45,136,275,147),(45,249,275,255),(365,167,520,178),(1693,45,1820,68),(1693,125,1820,140)],
 'blue':[(620,136,876,150),(620,247,876,255),(976,137,1203,147),(976,249,1203,255)],
 'green':[(1363,46,1590,58),(1363,135,1590,141),(1908,33,2018,57),(1908,135,2018,150)],
 'orange':[(1363,278,1590,288),(1363,368,1590,377),(1694,278,1822,288),(1694,368,1822,377)]}
fill_stats={}
for name,rects in fill_rects.items():
 vals=[]
 for x1,y1,x2,y2 in rects:
  a=rgba[y1:y2,x1:x2,:3];b=result[y1:y2,x1:x2,:3]
  assert np.array_equal(a,b),(name,'sampled fill altered')
  vals.append(a.reshape(-1,3))
 vals=np.vstack(vals);fill_stats[name]={'count':len(vals),'min_channel_range':[int(vals.min()),int(vals.min(1).max())],
  'channel_min':vals.min(0).tolist(),'channel_max':vals.max(0).tolist(),'median_rgb':np.median(vals,0).tolist(),
  'luma_min':float((vals@np.array([.2126,.7152,.0722])).min()),'sampled_pixels_unchanged':True}
assert np.array_equal(result[~support],rgba[~support])
assert np.array_equal(result[:,:,3],rgba[:,:,3])
Image.fromarray(result,'RGBA').save(TARGET,dpi=img.info.get('dpi',(71.9836,71.9836)))
changed=np.any(result[:,:,:3]!=rgba[:,:,:3],2)
report={'source':str(SOURCE),'target':str(TARGET),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
 'size':list(img.size),'source_unique_rgb':len(np.unique(rgba[:,:,:3].reshape(-1,3),axis=0)),
 'method':'Per-pixel measured ink family/background unmix; pure-black core plus antialias ramp; no resampling.',
 'ink_core_centroids_rgb':cores.tolist(),'support_luma_threshold':228.0,'background_seed_luma_threshold':234.0,
 'changed_pixels':int(changed.sum()),'pure_black_pixels':int(np.all(result[:,:,:3]==0,2).sum()),
 'pixels_outside_support_unchanged':True,'alpha_unchanged':True,'background_fill_samples':fill_stats,
 'ink_class_counts':{name:int((classes==k).sum()) for k,name in enumerate(['navy_text_arrow','gray_outline','blue_outline','green_outline','orange_outline'])},
 'limitations':'Raster AA coverage is inferred, since no complete vector source or separate alpha exists. Original pixel coordinates and all bright/fill pixels are retained.'}
if args.report:
 args.report.parent.mkdir(parents=True,exist_ok=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
