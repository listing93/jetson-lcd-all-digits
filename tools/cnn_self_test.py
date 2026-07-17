# -*- coding: utf-8 -*-
from __future__ import print_function
import cv2, numpy as np
from src.cnn_digit import decode_digit_cnn
PAT={0:(1,1,1,1,1,1,0),1:(0,1,1,0,0,0,0),2:(1,1,0,1,1,0,1),3:(1,1,1,1,0,0,1),4:(0,1,1,0,0,1,1),5:(1,0,1,1,0,1,1),6:(1,0,1,1,1,1,1),7:(1,1,1,0,0,0,0),8:(1,1,1,1,1,1,1),9:(1,1,1,1,0,1,1)}
def render(digit):
    im=np.full((64,40),225,np.uint8)
    seg=[((10,5),(30,10)),((29,8),(35,29)),((29,35),(35,56)),((10,54),(30,60)),((5,35),(11,56)),((5,8),(11,29)),((10,29),(30,35))]
    for on,(p1,p2) in zip(PAT[digit],seg): cv2.rectangle(im,p1,p2,55 if on else 205,-1)
    return im
for d in range(10):
    r=decode_digit_cnn(render(d),'models/tiny7seg_cnn_weights.npz',False)
    print('{} -> {} ({:.3f})'.format(d,r['digit'],r['confidence']))
    if r['digit']!=d: raise AssertionError('CNN self test failed')
blank=np.full((64,40),225,np.uint8)
r=decode_digit_cnn(blank,'models/tiny7seg_cnn_weights.npz',True)
print('blank -> {} ({:.3f})'.format(r['digit'],r['confidence']))
print('CNN SELF TEST PASSED')
