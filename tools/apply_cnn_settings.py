# -*- coding: utf-8 -*-
from __future__ import print_function
import argparse, datetime, json, os, shutil

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='config/layout.local.json')
    args=parser.parse_args()
    if not os.path.isfile(args.config):
        raise RuntimeError('找不到設定檔: {}'.format(args.config))
    stamp=datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    backup=args.config+'.before_cnn_'+stamp+'.bak'
    shutil.copy2(args.config,backup)
    with open(args.config,'r') as f: cfg=json.load(f)
    rec=cfg.setdefault('recognition',{})
    rec['digit_backend']='cnn'
    rec['cnn_model_path']='models/tiny7seg_cnn_weights.npz'
    rec['cnn_min_confidence']=0.58
    rec['min_digit_confidence']=0.52
    rec['manual_slots_lock']=True
    with open(args.config,'w') as f: json.dump(cfg,f,ensure_ascii=False,indent=2)
    print('已啟用 CNN 數字辨識。')
    print('模型: models/tiny7seg_cnn_weights.npz')
    print('備份:',backup)
if __name__=='__main__': main()
