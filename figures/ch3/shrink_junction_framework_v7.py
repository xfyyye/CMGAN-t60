#!/usr/bin/env python3
"""Set figure-1 junction diameter to 15 px; keep 3.5 px connections.
Default paths are adjacent to this script. Uses bundled Pillow and NumPy.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=HERE/'proposed_multitask_framework_v5.png');p.add_argument('--output',type=Path,default=HERE/'proposed_multitask_framework_v7.png');p.add_argument('--report',type=Path);args=p.parse_args()
report_path=args.report
im=Image.open(args.source).convert('RGBA');src=np.asarray(im).copy();C=src[:,:,:3].astype(float);H,W=C.shape[:2];yy,xx=np.mgrid[:H,:W]
CX,CY,RADIUS=1291.,195.5,7.5
LINE_X,LINE_Y,LINE_WIDTH=1290.974505020985,195.60871221054873,3.5
# The old dot occupied x1279..1303, y184..207. The small local selection
# covers its AA too, but starts after the visible incoming arrowhead body.
box=(1279,182,1306,210);x1,y1,x2,y2=box;roi=(xx>=x1)&(xx<x2)&(yy>=y1)&(yy<y2)
# Subpixel analytic circle coverage; only the junction dot is replaced.
# Supersampling is of the coverage formula, never of the source image.
circle=np.zeros((H,W),float);samples=16
for sy in (np.arange(samples)+.5)/samples-.5:
 for sx in (np.arange(samples)+.5)/samples-.5:
  circle+=((xx+sx-CX)**2+(yy+sy-CY)**2<=RADIUS**2)/(samples*samples)
vertical=np.clip(LINE_WIDTH/2+.5-np.abs(xx-LINE_X),0,1)
horizontal=np.clip(LINE_WIDTH/2+.5-np.abs(yy-LINE_Y),0,1)*(xx<=CX)
coverage=np.maximum(circle,np.maximum(vertical,horizontal))
# Recover neutral white backing from the nearest existing white pixel. The
# erased dot had hidden the cross lines, so those same centreline segments
# are restored through its former footprint to keep three-way continuity.
white=np.min(C,axis=2)>=251;B=C.copy();ay,ax=np.where(roi);todo=np.ones(len(ay),bool)
for _,dx,dy in sorted((dx*dx+dy*dy,dx,dy) for dy in range(-18,19) for dx in range(-18,19)):
 ids=np.flatnonzero(todo)
 if not len(ids):break
 y=ay[ids]+dy;x=ax[ids]+dx;ok=(y>=0)&(y<H)&(x>=0)&(x<W);ids=ids[ok];y=y[ok];x=x[ok];take=white[y,x];ids=ids[take];y=y[take];x=x[take];B[ay[ids],ax[ids]]=C[y,x];todo[ids]=False
assert not todo.any()
paint=roi&((~white)|(coverage>0))
result=src.copy();result[paint,:3]=np.clip(np.rint((1-coverage[paint,None])*B[paint]),0,255).astype(np.uint8)
assert np.array_equal(result[~roi],src[~roi])
assert np.array_equal(result[:,:,3],src[:,:,3])
# Incoming arrowhead body/tip pixels lie left of the selection and stay exact.
assert np.array_equal(result[180:211,1260:1279],src[180:211,1260:1279])
# Every restored path has dark core pixels all the way into the smaller dot.
L=result[:,:,:3]@np.array([.2126,.7152,.0722])
assert np.all(np.min(L[183:209,1289:1294],axis=1)<10)
assert np.all(np.min(L[194:198,1279:1293],axis=0)<10)
args.output.parent.mkdir(parents=True,exist_ok=True);Image.fromarray(result,'RGBA').save(args.output,dpi=im.info.get('dpi',(71.9836,71.9836)))
changed=np.any(result[:,:,:3]!=src[:,:,:3],2);area=float(circle.sum());ys,xs=np.where(circle>0)
report={'source':str(args.source),'output':str(args.output),'source_sha256':hashlib.sha256(args.source.read_bytes()).hexdigest(),'size':list(im.size),
 'method':'Replace only the old junction-dot footprint with a same-centre 15 px black dot; restore its occluded horizontal and vertical 3.5 px paths over nearby source white. No module or text redraw.',
 'selection_bbox_xyxy':list(box),'junction_centre_xy':[CX,CY],'old_dot_diameter_approx_px':23.5,'new_dot_radius_px':RADIUS,'new_dot_equivalent_area_diameter_px':float(2*np.sqrt(area/np.pi)),
 'new_dot_AA_support_bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],'line_width_px_unchanged':LINE_WIDTH,'line_centrelines_xy':[LINE_X,LINE_Y],
 'changed_pixels':int(changed.sum()),'outside_local_selection_byte_identical':True,'canvas_and_alpha_unchanged':True,'modules_text_frames_fills_unchanged':True,
 'incoming_arrowhead_body_byte_identical':True,'path_continuity_dark_core_horizontal_and_vertical':True,'old_dot_fringe_erased_to_nearby_white':True,'visual_qa':'Pending current 15 px preview inspection.'}
if report_path:
 report_path.parent.mkdir(parents=True,exist_ok=True)
 report_path.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
