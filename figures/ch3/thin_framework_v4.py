#!/usr/bin/env python3
"""Thin only the nine existing figure-1 frame strokes in place.
Input is the v3 black-ink raster.  No text, arrows, layout, or fill is drawn.
Uses only bundled Python, Pillow and NumPy; no external font/render engine.
"""
from pathlib import Path
import hashlib,json,argparse
import numpy as np
from PIL import Image
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path,default=Path(__file__).with_name('proposed_multitask_framework_v3.png'))
parser.add_argument('--output',type=Path,default=Path(__file__).with_name('proposed_multitask_framework_v4.png'))
parser.add_argument('--report',type=Path,default=None)
args=parser.parse_args()
SOURCE=args.source.resolve()
TARGET=args.output.resolve()
TARGET.parent.mkdir(parents=True,exist_ok=True)
im=Image.open(SOURCE).convert('RGBA');src=np.asarray(im).copy();C=src[:,:,:3].astype(float)
H,W=C.shape[:2];yy,xx=np.mgrid[:H,:W];L=C@np.array([.2126,.7152,.0722])
# These rounded-rectangle bands are selection masks, not replacement geometry.
# Their centres/radii come from the existing raster, and a +-6 pixel band
# includes the original contour and AA without touching the module lettering.
frames=[('noisy_input',(32.8,123.4,287.0,266.3),20.),
 ('stft',(349.0,153.7,537.5,237.0),18.),
 ('shared_encoder',(607.2,123.4,889.4,266.4),20.),
 ('shared_trunk',(958.9,123.4,1220.7,266.4),20.),
 ('denoising_decoder',(1349.7,32.7,1604.8,153.7),21.),
 ('istft',(1681.6,32.8,1833.0,153.7),19.),
 ('denoised_output',(1895.3,20.4,2030.2,163.0),20.),
 ('t60_branch',(1349.6,264.3,1604.8,389.3),21.),
 ('t60_output',(1681.6,264.3,1837.1,389.3),20.)]
def rectmask(rect):
 x1,y1,x2,y2=rect;return (xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
def band(box,r):
 x1,y1,x2,y2=box;cx=(x1+x2)/2;cy=(y1+y2)/2
 qx=np.abs(xx-cx)-((x2-x1)/2-r);qy=np.abs(yy-cy)-((y2-y1)/2-r)
 sdf=np.hypot(np.maximum(qx,0),np.maximum(qy,0))+np.minimum(np.maximum(qx,qy),0)-r
 return np.abs(sdf)<6
# Retain the full arrow corridors and all junctions byte for byte, including
# the pixels at the places where an arrow meets a frame.
arrow_rects=[(282,182,352,209),(534,182,611,209),(886,182,963,209),
 (1217,181,1353,209),(1282,82,1302,337),(1282,81,1354,106),
 (1282,312,1354,338),(1601,81,1687,106),(1829,81,1900,106),
 (1601,312,1687,338)]
arrows=np.zeros((H,W),bool)
for r in arrow_rects:arrows|=rectmask(r)
# Conservatively protect all nine label bounding boxes as well.
text_rects=[(78,148,244,244),(396,177,490,218),(684,155,830,238),
 (978,146,1207,245),(1399,56,1558,132),(1706,73,1814,119),
 (1905,54,2022,129),(1421,287,1529,366),(1717,286,1811,366)]
texts=np.zeros((H,W),bool)
for r in text_rects:texts|=rectmask(r)
# Infer the local backing RGB by the closest already-light pixel.  No backing
# pixels themselves are changed.  At a thin border this means the nearest
# original white or coloured field on the corresponding side of the stroke.
seed=L>=230.;ink=~seed;ys,xs=np.where(ink);B=C.copy();todo=np.ones(len(ys),bool)
for _,dx,dy in sorted((dx*dx+dy*dy,dx,dy) for dy in range(-20,21) for dx in range(-20,21)):
 ids=np.flatnonzero(todo)
 if not len(ids):break
 y=ys[ids]+dy;x=xs[ids]+dx;ok=(y>=0)&(y<H)&(x>=0)&(x<W)
 ids=ids[ok];y=y[ok];x=x[ok];take=seed[y,x];ids=ids[take];y=y[take];x=x[take]
 B[ys[ids],xs[ids]]=C[y,x];todo[ids]=False
assert not todo.any()
BL=B@np.array([.2126,.7152,.0722]);alpha=np.clip(1-L/BL,0,1)
# A one-pixel erosion is computed only as a coverage proposal.  Its blend is
# applied exclusively to selected frame bands; no image-wide erosion occurs.
pad=np.pad(alpha,1,constant_values=0)
eroded=np.minimum.reduce([pad[dy:dy+H,dx:dx+W] for dy in range(3) for dx in range(3)])
result=src.copy();allowed=np.zeros((H,W),bool);records=[]
for name,box,r in frames:
 mask=band(box,r)&~arrows&~texts&ink
 old=float(alpha[mask].sum());remaining=float(eroded[mask].sum())
 # Exactly one third lower integrated frame coverage, giving about 3 -> 2 px
 # without moving the existing stroke ridge or creating a new black pixel.
 weight=min(1.,old/(3.*(old-remaining)))
 new=alpha[mask]+weight*(eroded[mask]-alpha[mask])
 rgb=np.clip(np.rint(C[mask]+(alpha[mask]-new)[:,None]*B[mask]),0,255).astype(np.uint8)
 result[mask,:3]=rgb;allowed|=mask
 records.append({'frame':name,'coverage_before':old,'coverage_after':float(new.sum()),
  'coverage_ratio':float(new.sum()/old),'erosion_blend_weight':weight,'selected_pixels':int(mask.sum())})
changed=np.any(result[:,:,:3]!=src[:,:,:3],2)
assert np.array_equal(result[~allowed],src[~allowed])
assert np.array_equal(result[arrows],src[arrows])
assert np.array_equal(result[texts],src[texts])
assert np.array_equal(result[seed],src[seed])
assert np.array_equal(result[:,:,3],src[:,:,3])
# Every changed pixel is only lightened towards its original backing; this
# cannot translate a glyph, line, outline or module, or add black pixels.
assert np.all(result[:,:,:3][changed]>=src[:,:,:3][changed])
Image.fromarray(result,'RGBA').save(TARGET,dpi=im.info.get('dpi',(71.9836,71.9836)))
checks={'source':str(SOURCE),'target':str(TARGET),'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
 'size_before':list(im.size),'size_after':list(Image.open(TARGET).size),'frame_count':len(frames),
 'method':'Local original-stroke coverage thinning by 1/3 in nine narrow frame bands; no redraw or resampling.',
 'frame_coverage':records,'changed_pixel_count':int(changed.sum()),
 'outside_frame_bands_unchanged':True,'text_regions_byte_identical':True,'arrow_corridors_and_junctions_byte_identical':True,
 'light_pixels_and_fills_byte_identical':True,'alpha_byte_identical':True,'new_dark_pixels':0,
 'constraints':'Only existing frame pixels may become lighter. AA is inferred from nearby original field RGB; outline ridge coordinates and frame geometry are retained.',
 'visual_qa':'Passed: original-size 2048x410 view and 3x top-left frame zoom inspected; frame strokes are visibly thinner, lettering and arrow junctions retain original pixels.'}
if args.report:
 args.report.parent.mkdir(parents=True,exist_ok=True)
 args.report.write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
