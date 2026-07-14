# Jetson Nano 七段 LCD 全部數字辨識

這個專案是給 **Jetson Nano B01 4GB、JetPack 4.x、Ubuntu 18.04、Python 3.6** 使用的輕量版本。

目標是辨識固定版型溫溼度計面板中的全部七段數字：

- 溫度 3 格，例如 `26.8`
- 時間 4 格，例如 `12:08`
- 濕度 2 格，例如 `59`

核心方法參考 PyImageSearch 的七段顯示器辨識概念，但加入：

1. USB Camera 擷取
2. 面板四邊形偵測
3. 透視校正
4. 每個數字格一次性校正
5. 七段線段判斷
6. 多張影像投票
7. 反光、模糊與低信心拒絕
8. CSV、JSONL 與證據圖片輸出

本專案不需要 PyTorch、YOLO、PaddleOCR 或 Tesseract。

---

## 1. 解壓縮後的資料夾

```text
jetson-lcd-all-digits/
├── config/layout.example.json
├── scripts/install_jetson.sh
├── src/
├── tools/
├── run_once.py
├── run_monitor.py
└── systemd/lcd-reader.service
```

---

## 2. 在 Jetson Nano 安裝

```bash
cd ~/jetson-lcd-all-digits
bash scripts/install_jetson.sh
```

確認 Camera：

```bash
ls -l /dev/video*
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
```

執行自我測試：

```bash
python3 tools/self_test.py
```

看到 `SELF TEST PASSED` 才繼續。

---

## 3. 預覽 USB Camera

```bash
python3 tools/preview_camera.py --device 0
```

- `q`：離開
- `s`：儲存 `preview.jpg`

若 Camera 是 `/dev/video1`：

```bash
python3 tools/preview_camera.py --device 1
```

---

## 4. 第一次校正九個數字格

```bash
python3 tools/calibrate_layout.py --device 0
```

程式會依序要求框選：

1. 溫度十位
2. 溫度個位
3. 溫度小數位
4. 小時十位
5. 小時個位
6. 分鐘十位
7. 分鐘個位
8. 濕度十位
9. 濕度個位

每次只框一個完整七段數字，不要把小數點、冒號或百分比符號框進去。

校正後會建立：

```text
config/layout.local.json
calibration_frame.jpg
calibration_panel.jpg
```

自動找不到面板時：

```bash
python3 tools/calibrate_layout.py --device 0 --manual-corners
```

然後在畫面點面板四角。

---

## 5. 單次辨識

```bash
python3 run_once.py \
  --device 0 \
  --burst 12 \
  --burst-fps 5 \
  --show
```

成功輸出範例：

```json
{
  "accepted": true,
  "fields": {
    "temperature_c": 26.8,
    "clock": "12:08",
    "humidity_pct": 59
  }
}
```

`accepted: false` 表示畫質、數字信心或多幀一致率不足。程式不會硬猜。

---

## 6. 定時辨識

建議先每 10 秒辨識一次，每次取 12 張、5 FPS：

```bash
python3 run_monitor.py \
  --device 0 \
  --interval 10 \
  --burst 12 \
  --burst-fps 5 \
  --retries 2 \
  --save-rejects
```

輸出：

```text
output/readings.csv
output/readings.jsonl
output/evidence/
output/rejects/
```

---

## 7. 用已拍攝照片測試

```bash
python3 run_image.py sample.jpg --show
```

這仍需要先完成 `config/layout.local.json` 校正，而且照片中的裝置版型必須相同。

---

## 8. 常見調整

編輯：

```bash
nano config/layout.local.json
```

### 線段常消失

```json
"segment_activation_threshold": 0.16
```

### 幽靈線段常被誤判

```json
"segment_activation_threshold": 0.24
```

### 偶爾有一兩張錯誤

```json
"min_agreement_ratio": 0.80
```

並增加：

```bash
--burst 16
```

### 反光太嚴重

先改燈光位置、使用柔光與偏光鏡，不要先把反光門檻放得很寬。被反光完全遮住的線段無法靠二值化復原。

---

## 9. GitHub 推送與 Jetson 下載

### Windows 推到 GitHub

```bash
cd jetson-lcd-all-digits
git init
git add .
git commit -m "Initial Jetson LCD digit reader"
git branch -M main
git remote add origin git@github.com:你的帳號/jetson-lcd-all-digits.git
git push -u origin main
```

### Jetson 從 GitHub 下載

```bash
cd ~
git clone git@github.com:你的帳號/jetson-lcd-all-digits.git
cd jetson-lcd-all-digits
bash scripts/install_jetson.sh
```

Windows 更新後：

```bash
git add .
git commit -m "Update recognition"
git push
```

Jetson 更新：

```bash
cd ~/jetson-lcd-all-digits
git pull --ff-only
```

`config/layout.local.json` 不會推到 GitHub，因為它是針對你的 Camera 與實際面板所做的本機校正。

---

## 10. 開機自動執行

先編輯：

```bash
nano systemd/lcd-reader.service
```

把 `User` 和 `/home/jetson/` 改成實際使用者與路徑，再執行：

```bash
sudo cp systemd/lcd-reader.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable lcd-reader.service
sudo systemctl start lcd-reader.service
sudo systemctl status lcd-reader.service
```

即時日誌：

```bash
journalctl -u lcd-reader.service -f
```
