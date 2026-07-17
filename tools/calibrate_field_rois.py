# -*- coding: utf-8 -*-
from __future__ import print_function

import argparse
import datetime
import json
import os
import shutil
import sys

import cv2

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.camera import USBCamera
from src.panel import locate_panel, warp_panel


FIELD_ORDER = [
    ("temperature", "框選完整溫度欄位，例如 25.8"),
    ("time", "框選完整時間欄位，例如 10:27"),
    ("humidity", "框選完整濕度欄位，例如 56"),
]


class RectangleSelector(object):
    def __init__(self, image, title, instruction):
        self.image = image
        self.title = title
        self.instruction = instruction
        self.start = None
        self.current = None
        self.rect = None
        self.dragging = False

    def callback(self, event, x, y, flags, parameter):
        _ = flags
        _ = parameter
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = (x, y)
            self.current = (x, y)
            self.dragging = True
        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.current = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and self.dragging:
            self.current = (x, y)
            self.dragging = False
            self._update_rect()

    def _update_rect(self):
        if self.start is None or self.current is None:
            self.rect = None
            return
        x1 = min(self.start[0], self.current[0])
        y1 = min(self.start[1], self.current[1])
        x2 = max(self.start[0], self.current[0])
        y2 = max(self.start[1], self.current[1])
        if x2 - x1 >= 5 and y2 - y1 >= 5:
            self.rect = [x1, y1, x2 - x1, y2 - y1]

    def run(self):
        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.title, self.callback)

        while True:
            display = self.image.copy()
            cv2.putText(
                display,
                self.instruction,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
            )
            cv2.putText(
                display,
                "Drag mouse. Enter/Space=confirm, R=reset, Esc=cancel",
                (12, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                1,
            )

            if self.start is not None and self.current is not None:
                x1 = min(self.start[0], self.current[0])
                y1 = min(self.start[1], self.current[1])
                x2 = max(self.start[0], self.current[0])
                y2 = max(self.start[1], self.current[1])
                cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            cv2.imshow(self.title, display)
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 32):
                if self.rect is not None:
                    cv2.destroyWindow(self.title)
                    return self.rect
            elif key in (ord("r"), ord("R")):
                self.start = None
                self.current = None
                self.rect = None
                self.dragging = False
            elif key == 27:
                cv2.destroyWindow(self.title)
                return None


def load_config(path):
    with open(path, "r") as handle:
        return json.load(handle)


def get_panel_from_camera(config, device, width, height):
    with USBCamera(device=device, width=width, height=height, fps=10) as camera:
        camera.warmup()
        frame = camera.read()

    panel_cfg = config.get("panel", {})
    quad, mode, score, details = locate_panel(frame, panel_cfg)
    _ = mode
    _ = score
    _ = details
    if quad is None:
        raise RuntimeError("找不到面板，請先完成面板四角校正")

    panel, matrix = warp_panel(
        frame,
        quad,
        width=int(panel_cfg.get("width", 900)),
        height=int(panel_cfg.get("height", 650)),
    )
    _ = matrix
    return panel


def main():
    parser = argparse.ArgumentParser(
        description="只框三個完整欄位，不再框每個 digit。"
    )
    parser.add_argument("--config", default="config/layout.local.json")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--panel-image",
        help="已拉正的面板圖片；省略時直接從 Camera 拍攝",
    )
    args = parser.parse_args()

    config = load_config(args.config)

    if args.panel_image:
        panel = cv2.imread(args.panel_image)
        if panel is None:
            raise RuntimeError("無法讀取 {}".format(args.panel_image))
    else:
        panel = get_panel_from_camera(
            config,
            device=args.device,
            width=args.width,
            height=args.height,
        )

    result = {}
    for name, instruction in FIELD_ORDER:
        selector = RectangleSelector(
            panel,
            "field_roi_{}".format(name),
            instruction,
        )
        rect = selector.run()
        if rect is None:
            print("已取消，設定未變更。")
            cv2.destroyAllWindows()
            return
        result[name] = {
            "rect": rect,
            "source": "manual_field_roi",
        }

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = args.config + ".before_manual_field_rois_" + stamp + ".bak"
    shutil.copy2(args.config, backup)

    config["field_rois"] = result
    with open(args.config, "w") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)

    cv2.destroyAllWindows()
    print("三個欄位 ROI 已儲存。")
    for name in ("temperature", "time", "humidity"):
        print("  {}: {}".format(name, result[name]["rect"]))
    print("備份：{}".format(backup))


if __name__ == "__main__":
    main()
