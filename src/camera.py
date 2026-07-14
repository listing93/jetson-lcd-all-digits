# -*- coding: utf-8 -*-
from __future__ import print_function

import time
import cv2


class USBCamera(object):
    def __init__(self, device=0, width=1280, height=720, fps=10, use_mjpg=True):
        self.device = int(device)
        backend = getattr(cv2, "CAP_V4L2", 0)
        self.cap = cv2.VideoCapture(self.device, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(self.device)
        if not self.cap.isOpened():
            raise RuntimeError("無法開啟 USB Camera：/dev/video{}".format(self.device))

        if use_mjpg:
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            self.cap.set(cv2.CAP_PROP_FOURCC, fourcc)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        self.cap.set(cv2.CAP_PROP_FPS, float(fps))
        if hasattr(cv2, "CAP_PROP_BUFFERSIZE"):
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def warmup(self, seconds=1.5):
        end = time.time() + float(seconds)
        while time.time() < end:
            self.cap.read()
            time.sleep(0.02)

    def read(self):
        ok, frame = self.cap.read()
        if not ok or frame is None:
            raise RuntimeError("Camera 讀取失敗")
        return frame

    def burst(self, count=12, burst_fps=5.0):
        frames = []
        delay = 0.0 if burst_fps <= 0 else 1.0 / float(burst_fps)
        for _ in range(int(count)):
            started = time.time()
            frames.append(self.read())
            elapsed = time.time() - started
            if delay > elapsed:
                time.sleep(delay - elapsed)
        return frames

    def info(self):
        return {
            "width": int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(self.cap.get(cv2.CAP_PROP_FPS)),
        }

    def close(self):
        if self.cap is not None:
            self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
