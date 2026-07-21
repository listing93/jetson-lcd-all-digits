# -*- coding: utf-8 -*-
from __future__ import print_function

import platform
import sys

import cv2
import numpy
import torch


print("python={}".format(sys.version))
print("platform={}".format(platform.platform()))
print("torch={}".format(torch.__version__))
print("numpy={}".format(numpy.__version__))
print("opencv={}".format(cv2.__version__))
print("cuda_available={}".format(
    torch.cuda.is_available()
))
print("cudnn={}".format(
    torch.backends.cudnn.version()
))

if torch.cuda.is_available():
    print("gpu={}".format(
        torch.cuda.get_device_name(0)
    ))
    tensor = torch.randn(2, 3).cuda()
    print("cuda_tensor={}".format(tensor))
