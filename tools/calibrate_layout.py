#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import json
import os
import shutil
import sys

import cv2
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.camera import USBCamera
from src.panel import find_panel_quad, warp_panel
from src.quality import quality_metrics


def manual_points(frame):
    points = []
    def callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))
    name = "manual corners"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(name, callback)
    try:
        while len(points) < 4:
            canvas = frame.copy()
            for i, p in enumerate(points):
                cv2.circle(canvas, p, 7, (0, 0, 255), -1)
                cv2.putText(canvas, str(i + 1), p, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)
            cv2.putText(canvas, "Click 4 LCD corners; ESC cancels", (20,35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
            cv2.imshow(name, canvas)
            if (cv2.waitKey(20) & 0xFF) in (27, ord('c'), ord('C')):
                return None
    finally:
        cv2.destroyWindow(name)
    return np.asarray(points, dtype=np.float32)


def select_rect(image, title):
    print("請選擇：{}（左鍵點第一角，再點對角）".format(title))
    state = {"first": None, "second": None, "done": False, "mouse": None}
    def callback(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN:
            if state["first"] is None:
                state["first"] = (x, y)
            else:
                state["second"] = (x, y); state["done"] = True
        elif event == cv2.EVENT_RBUTTONDOWN:
            state.update({"first": None, "second": None, "done": False})
    name = "select field ROI"
    cv2.namedWindow(name, cv2.WINDOW_NORMAL); cv2.setMouseCallback(name, callback)
    try:
        while True:
            canvas = image.copy()
            cv2.putText(canvas, title, (15,28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 2)
            if state["first"] is not None:
                end = state["second"] or state["mouse"]
                if end is not None: cv2.rectangle(canvas, state["first"], end, (0,255,0), 2)
            cv2.imshow(name, canvas)
            if state["done"]:
                x1,y1=state["first"]; x2,y2=state["second"]
                left,right=sorted((x1,x2)); top,bottom=sorted((y1,y2))
                if right-left >= 15 and bottom-top >= 15:
                    return [int(left),int(top),int(right-left),int(bottom-top)]
                state.update({"first":None,"second":None,"done":False})
            if (cv2.waitKey(20)&0xFF) in (27,ord('c'),ord('C')): return None
    finally:
        cv2.destroyWindow(name)


def select_centers(image, field_rect, count, title):
    x,y,w,h=[int(v) for v in field_rect]
    points=[]
    def callback(event, px, py, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points)<count:
            points.append((px,py))
        elif event == cv2.EVENT_RBUTTONDOWN and points:
            points.pop()
    name="digit centers"
    cv2.namedWindow(name,cv2.WINDOW_NORMAL); cv2.setMouseCallback(name,callback)
    try:
        while len(points)<count:
            canvas=image.copy(); cv2.rectangle(canvas,(x,y),(x+w,y+h),(255,255,0),2)
            cv2.putText(canvas,"{}: click {} digit centers; right click undo".format(title,count),(15,28),cv2.FONT_HERSHEY_SIMPLEX,0.52,(0,0,255),2)
            for i,p in enumerate(points):
                cv2.circle(canvas,p,7,(0,255,0),-1); cv2.putText(canvas,str(i+1),p,cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
            cv2.imshow(name,canvas)
            if (cv2.waitKey(20)&0xFF) in (27,ord('c'),ord('C')): return None
    finally:
        cv2.destroyWindow(name)
    return sorted(points,key=lambda p:p[0])


def slots_from_centers(field_rect, centers, width_scale=0.78):
    x,y,w,h=[float(v) for v in field_rect]
    xs=[float(p[0]) for p in centers]
    slots=[]
    for i,cx in enumerate(xs):
        gaps=[]
        if i>0: gaps.append(cx-xs[i-1])
        if i<len(xs)-1: gaps.append(xs[i+1]-cx)
        nearest=min(gaps) if gaps else w
        sw=max(18.0,min(w*0.42,nearest*width_scale))
        left=max(x,cx-sw/2.0); right=min(x+w,cx+sw/2.0)
        slots.append([int(round(left)),int(round(y)),int(round(right-left)),int(round(h))])
    return slots


def choose_best_frame(frames):
    scored=[(quality_metrics(f)["score"],f) for f in frames]; scored.sort(key=lambda z:z[0],reverse=True); return scored[0][1]


def draw_preview(panel, config):
    out=panel.copy(); colors={"temperature_c":(0,200,0),"lower_display":(255,140,0),"humidity_pct":(200,0,200)}
    for field in config.get("fields",[]):
        color=colors.get(field.get("name"),(0,200,0)); r=field.get("rect")
        if r:
            x,y,w,h=map(int,r); cv2.rectangle(out,(x,y),(x+w,y+h),color,3); cv2.putText(out,field.get("name"),(x,max(20,y-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,color,2)
        for slot in field.get("slots",[]):
            r=slot.get("rect"); x,y,w,h=map(int,r); cv2.rectangle(out,(x,y),(x+w,y+h),color,2)
    for ind in config.get("indicators",[]):
        r=ind.get("rect")
        if r:
            x,y,w,h=map(int,r); cv2.rectangle(out,(x,y),(x+w,y+h),(0,255,255),2)
    return out


def main():
    p=argparse.ArgumentParser(); p.add_argument('--template',default='config/layout.example.json'); p.add_argument('--output',default='config/layout.local.json'); p.add_argument('--device',type=int,default=0); p.add_argument('--image'); p.add_argument('--manual-corners',action='store_true'); a=p.parse_args()
    with open(a.template,'r') as f: config=json.load(f)
    if a.image:
        frame=cv2.imread(a.image)
        if frame is None: raise RuntimeError('無法讀取照片')
    else:
        with USBCamera(a.device,1280,720,10) as cam:
            cam.warmup(); frame=choose_best_frame(cam.burst(12,5))
    quad=None
    if not a.manual_corners:
        quad,score=find_panel_quad(frame,config.get('panel',{})); print('自動面板分數:',score)
    if quad is None:
        quad=manual_points(frame)
    if quad is None: return 1
    pw=int(config['panel']['width']); ph=int(config['panel']['height']); panel, _ = warp_panel(frame,quad,pw,ph)
    cv2.imwrite('calibration_frame.jpg',frame); cv2.imwrite('calibration_panel.jpg',panel)
    os.makedirs('config',exist_ok=True); cv2.imwrite(config['panel'].get('reference_image','config/reference_frame.jpg'),frame)
    fh,fw=frame.shape[:2]; config['panel']['fallback_quad_norm']=[[float(x)/fw,float(y)/fh] for x,y in quad]

    specs=[('temperature_c','溫度三位數',3),('lower_display','左下四位數',4),('humidity_pct','濕度兩位數',2)]
    for name,title,count in specs:
        field=next(f for f in config['fields'] if f['name']==name)
        rect=select_rect(panel,title+'完整數字區（不要含 IN、°C、%）')
        if rect is None: return 1
        centers=select_centers(panel,rect,count,title)
        if centers is None: return 1
        field['rect']=rect
        generated=slots_from_centers(rect,centers,0.78 if count!=4 else 0.74)
        for slot,r in zip(field['slots'],generated): slot['rect']=r
        field['slot_ratios']=[]

    colon=select_rect(panel,'只框時間冒號的兩個點')
    if colon is None: return 1
    config['indicators'][0]['rect']=colon
    config['recognition']['slot_mode']='manual_centers'
    if os.path.exists(a.output): shutil.copy2(a.output,a.output+'.backup')
    with open(a.output,'w') as f: json.dump(config,f,ensure_ascii=False,indent=2)
    preview=draw_preview(panel,config); cv2.imwrite('calibration_layout_preview.jpg',preview)
    print('校正完成:',a.output); print('請查看 calibration_layout_preview.jpg')
    return 0

if __name__=='__main__':
    sys.exit(main())
