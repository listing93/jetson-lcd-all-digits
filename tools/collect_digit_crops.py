# -*- coding: utf-8 -*-
from __future__ import print_function
import argparse, datetime, json, os
import cv2
from src.reader import crop_rect

def main():
    p=argparse.ArgumentParser(); p.add_argument('panel_image'); p.add_argument('--config',default='config/layout.local.json'); p.add_argument('--out',default='cnn_crops'); a=p.parse_args()
    panel=cv2.imread(a.panel_image)
    if panel is None: raise RuntimeError('無法讀取 {}'.format(a.panel_image))
    with open(a.config,'r') as f: cfg=json.load(f)
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    for field in cfg.get('fields',[]):
        for slot in field.get('slots',[]):
            name=slot.get('name','slot'); folder=os.path.join(a.out,name); os.makedirs(folder,exist_ok=True)
            crop=crop_rect(panel,slot['rect']); path=os.path.join(folder,stamp+'.jpg'); cv2.imwrite(path,crop); print(path)
if __name__=='__main__': main()
