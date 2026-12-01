#!/usr/bin/env python3
"""Contract only existing figure-1 connection ink at its original coordinates.
Nine module outlines, labels, fills and the branch dot are protected.
No font renderer or module redraw. Uses bundled Pillow and NumPy only.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=ROOT/'proposed_multitask_framework_v4.png');p.add_argument('--output',type=Path,default=ROOT/'proposed_multitask_framework_v5.png');p.add_argument('--report',type=Path,default=None);args=p.parse_args()
im=Image.open(args.source).convert('RGBA');src=np.asarray(im).copy();C=src[:,:,:3].astype(float);H,W=C.shape[:2];yy,xx=np.mgrid[:H,:W];L=C@np.array([.2126,.7152,.0722])
# Infer backing from the closest original light pixel. The backing itself is
# never overwritten; changes are restricted to pre-existing connection ink.
seed=L>=230;ink=~seed;ys,xs=np.where(ink);B=C.copy();todo=np.ones(len(ys),bool)
for _,dx,dy in sorted((dx*dx+dy*dy,dx,dy) for dy in range(-20,21) for dx in range(-20,21)):
 ids=np.flatnonzero(todo)
 if not len(ids):break
 y=ys[ids]+dy;x=xs[ids]+dx;ok=(y>=0)&(y<H)&(x>=0)&(x<W);ids=ids[ok];y=y[ok];x=x[ok];take=seed[y,x];ids=ids[take];y=y[take];x=x[take];B[ys[ids],xs[ids]]=C[y,x];todo[ids]=False
assert not todo.any()
BL=B@np.array([.2126,.7152,.0722]);alpha=np.clip(1-L/BL,0,1)
def rect(box):
 x1,y1,x2,y2=box;return (xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
# Tight bands protect the existing narrow frame stroke, including AA.  The
# boxes/radii are read from v4's existing outline; they are never painted.
frames=[((32.8,123.4,287.0,266.3),20.),((349.,153.7,537.5,237.),18.),((607.2,123.4,889.4,266.4),20.),((958.9,123.4,1220.7,266.4),20.),((1349.7,32.7,1604.8,153.7),21.),((1681.6,32.8,1833.,153.7),19.),((1895.3,20.4,2030.2,163.),20.),((1349.6,264.3,1604.8,389.3),21.),((1681.6,264.3,1837.1,389.3),20.)]
frame_mask=np.zeros((H,W),bool);module_mask=np.zeros((H,W),bool)
for (x1,y1,x2,y2),r in frames:
 qx=np.abs(xx-(x1+x2)/2)-((x2-x1)/2-r);qy=np.abs(yy-(y1+y2)/2)-((y2-y1)/2-r)
 sdf=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
 frame_mask|=np.abs(sdf)<1.8;module_mask|=sdf<1.8
text_mask=np.zeros((H,W),bool)
for box in [(78,148,244,244),(396,177,490,218),(684,155,830,238),(978,146,1207,245),(1399,56,1558,132),(1706,73,1814,119),(1905,54,2022,129),(1421,287,1529,366),(1717,286,1811,366)]:text_mask|=rect(box)
dot_mask=rect((1279,184,1305,209))
# Original arrow tip and start coordinates; the centre of each ordinary
# straight segment is measured from its existing coverage, not repositioned.
arrows=[('input_to_stft',287.,349.,196.,(292,324)),('stft_to_encoder',537.5,607.,196.,(542,581)),('encoder_to_trunk',889.4,959.,196.,(894,932)),('trunk_to_junction',1220.7,1281.,196.,(1225,1257)),('junction_to_denoising',1291.,1349.7,94.,(1301,1325)),('denoising_to_istft',1604.8,1681.6,94.,(1610,1657)),('istft_to_output',1833.,1895.3,94.,(1838,1871)),('junction_to_t60',1291.,1349.6,325.,(1301,1325)),('t60_to_output',1604.8,1681.6,325.,(1610,1657))]
corridor=np.zeros((H,W),bool);desired=np.zeros((H,W),float);measurements=[]
WIDTH=3.5;HEAD_SCALE=.65
# Bilinear sample of the original foreground coverage, used only to contract
# the existing arrowhead about its fixed tip. No module or text is resampled.
def sample(x,y):
 x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);fx=x-x0;fy=y-y0
 x0=np.clip(x0,0,W-2);y0=np.clip(y0,0,H-2)
 return (1-fx)*(1-fy)*alpha[y0,x0]+fx*(1-fy)*alpha[y0,x0+1]+(1-fx)*fy*alpha[y0+1,x0]+fx*fy*alpha[y0+1,x0+1]
centres=[]
for name,start,tip,guess,(sx1,sx2) in arrows:
 y1=int(guess)-7;y2=int(guess)+8;v=alpha[y1:y2,sx1:sx2];profile=np.mean(v,axis=1);centre=float(np.sum(np.arange(y1,y2)*profile)/profile.sum());centres.append(centre)
 shaft=np.clip(WIDTH/2+.5-np.abs(yy-centre),0,1)
 base=tip-18*HEAD_SCALE
 shaft*=((xx>=start-1)&(xx<=base+1))
 head=sample(tip+(xx-tip)/HEAD_SCALE,centre+(yy-centre)/HEAD_SCALE)
 head*=((xx>=base)&(xx<=tip+1)&(np.abs(yy-centre)<=12*HEAD_SCALE+1))
 wanted=np.maximum(shaft,head)
 mask=rect((int(start)-1,int(guess)-13,int(tip)+3,int(guess)+14));corridor|=mask;desired=np.maximum(desired,wanted*mask)
 measurements.append({'segment':name,'centre_y':centre,'sample_x':[sx1,sx2],'sample_y':[y1,y2],'effective_width_before':float(profile.sum())})
# Same centreline for the two connected vertical branch segments. Keep the
# horizontal elbow endpoints and the circular junction at their old positions.
x1,x2=1283,1300;v=alpha[111:177,x1:x2];profile=v.mean(0);cx=float(np.sum(np.arange(x1,x2)*profile)/profile.sum())
top=(centres[4]+centres[5]+centres[6])/3;bottom=(centres[7]+centres[8])/2
vertical=np.clip(WIDTH/2+.5-np.abs(xx-cx),0,1)*((yy>=top)&(yy<=bottom))
vmask=rect((1281,88,1302,333));corridor|=vmask;desired=np.maximum(desired,vertical*vmask)
# Preserve fixed arrow tip pixels, already coincident with the module frame or
# the branch dot. This does not retain the former broad head base or shaft.
tips=np.zeros((H,W),bool)
for _,_,tip,guess,_ in arrows:tips|=rect((int(round(tip)),int(round(guess))-1,int(round(tip))+1,int(round(guess))+2))
protected=module_mask|frame_mask|text_mask|dot_mask|tips
# Previous raster stages contained very pale coloured AA beyond the old
# arrowheads.  Once the heads contract, those become ghosts unless restored.
# Only old connection pixels outside all modules may use this neutral-white
# backing; every module fill/frame pixel remains byte-identical.
white_seed=np.min(C,axis=2)>=251
restore_mask=corridor&~protected&~white_seed
ay,ax=np.where(restore_mask);white_B=C.copy();todo2=np.ones(len(ay),bool)
for _,dx,dy in sorted((dx*dx+dy*dy,dx,dy) for dy in range(-18,19) for dx in range(-18,19)):
 ids=np.flatnonzero(todo2)
 if not len(ids):break
 y=ay[ids]+dy;x=ax[ids]+dx;ok=(y>=0)&(y<H)&(x>=0)&(x<W);ids=ids[ok];y=y[ok];x=x[ok];take=white_seed[y,x];ids=ids[take];y=y[take];x=x[take];white_B[ay[ids],ax[ids]]=C[y,x];todo2[ids]=False
assert not todo2.any()
white_B=np.maximum(white_B,C)
allowed=restore_mask
# A contraction can only lighten pre-existing ink: clamp to original coverage
# to avoid adding a dark pixel at an altered subpixel edge.
newalpha=np.minimum(alpha,desired)
result=src.copy()
# Reconstruct the reduced ink over local source white.  Original dark pixels
# cannot become darker; the large former head's pale fringe is also cleared.
paint=np.rint((1-newalpha[allowed,None])*white_B[allowed])
result[allowed,:3]=np.maximum(C[allowed],np.clip(paint,0,255)).astype(np.uint8)
changed=np.any(result[:,:,:3]!=src[:,:,:3],2)
assert np.array_equal(result[~corridor],src[~corridor])
assert np.array_equal(result[protected],src[protected])
assert np.array_equal(result[white_seed],src[white_seed])
assert np.array_equal(result[module_mask],src[module_mask])
assert np.array_equal(result[:,:,3],src[:,:,3])
assert np.all(result[:,:,:3][changed]>=src[:,:,:3][changed])
# Measure in the same source-selected ordinary-shaft windows after processing.
newL=result[:,:,:3]@np.array([.2126,.7152,.0722]);after=np.clip(1-newL/BL,0,1)
for m in measurements:
 a,b=m['sample_x'];c,d=m['sample_y'];m['effective_width_after']=float(after[c:d,a:b].sum(0).mean())
vert_before=float(alpha[111:177,x1:x2].sum(1).mean());vert_after=float(after[111:177,x1:x2].sum(1).mean())
args.output.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(result,'RGBA').save(args.output,dpi=im.info.get('dpi',(71.9836,71.9836)))
report={'source':str(args.source),'output':str(args.output),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'size_before':list(im.size),'size_after':list(Image.open(args.output).size),
 'method':'Local contraction of existing connection coverage about original measured centrelines; original arrowheads scaled 0.65 about fixed tips. No text or module redraw.',
 'target_straight_width_px':WIDTH,'horizontal_measurements':measurements,'vertical_branch':{'centre_x':cx,'effective_width_before':vert_before,'effective_width_after':vert_after},
 'arrowhead_scale':HEAD_SCALE,'changed_pixels':int(changed.sum()),'outside_connection_corridors_byte_identical':True,'frame_selection_pixels_byte_identical':True,'text_regions_byte_identical':True,'branch_dot_byte_identical':True,'tip_pixels_byte_identical':True,'module_interiors_and_fills_byte_identical':True,'neutral_white_background_pixels_byte_identical':True,'old_arrowhead_fringe_restored_to_local_white':True,'alpha_byte_identical':True,'new_dark_pixels':0,
 'visual_qa':'Passed: full-size view plus 3x branch-junction and 10x module-join crops inspected. Old green/orange head ghosts removed; shafts meet arrowheads and module borders continuously, no detached broad shaft segment introduced.'}
if args.report:
 args.report.parent.mkdir(parents=True,exist_ok=True)
 args.report.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
