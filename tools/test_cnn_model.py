# -*- coding: utf-8 -*-
from __future__ import print_function
import argparse, cv2, json
from src.cnn_digit import decode_digit_cnn

def main():
    p=argparse.ArgumentParser(); p.add_argument('image'); p.add_argument('--model',default='models/tiny7seg_cnn_weights.npz'); p.add_argument('--allow-blank',action='store_true'); a=p.parse_args()
    image=cv2.imread(a.image)
    if image is None: raise RuntimeError('無法讀取 {}'.format(a.image))
    result=decode_digit_cnn(image,a.model,allow_blank=a.allow_blank)
    result.pop('gray',None); result.pop('binary',None)
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
