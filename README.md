# Jetson Nano LCD Reader 

適用環境：Jetson Nano B01 4GB、JetPack 4.x、Ubuntu 18.04、Python 3.6、OpenCV 3.2。

## 1. 更新後必須重新校正

```bash
cd ~/jetson-lcd-all-digits
cp config/layout.local.json config/layout.local.old.json 2>/dev/null || true
python3 tools/calibrate_layout.py --device 0 --manual-corners
```

校正操作：

1. 點 LCD 面板四角。
2. 選完整溫度三位數區域，不包含 `°C`。
3. 選左下完整四位數區域，包含中間冒號間距。
4. 選完整濕度兩位數區域，不包含 `%`。
5. 選冒號的兩個點。

每個矩形都用「左鍵點第一角，再點對角」完成，不需要 Enter 或 Space。

完成後會產生：

```text
config/layout.local.json
config/reference_frame.jpg
calibration_panel.jpg
calibration_layout_preview.jpg
```

先開啟預覽確認自動產生的數字格：

```bash
xdg-open calibration_layout_preview.jpg
```

如果數字格略偏，可修改 `config/layout.local.json` 中各欄位的 `slot_ratios`，再重新執行校正。通常先重新框完整欄位會更簡單。

## 2. 自我測試

```bash
python3 tools/self_test.py
```

應出現：

```text
SELF TEST PASSED
```

## 3. 單次辨識

新版預設取 24 張、2 FPS，約 12 秒，目的是涵蓋時間與日期的切換週期。

```bash
python3 run_once.py --device 0
```

若裝置完整切換週期超過 12 秒：

```bash
python3 run_once.py --device 0 --burst 36 --burst-fps 2
```

## 4. 每分鐘持續監測

```bash
python3 run_monitor.py \
  --device 0 \
  --interval 60 \
  --burst 24 \
  --burst-fps 2 \
  --retries 0
```

按 `Ctrl + C` 正常停止後，會自動產生 HTML、TXT、JSON 報告。

開啟最新報告：

```bash
LATEST_SESSION=$(ls -td output/sessions/session_* | head -1)
xdg-open "$LATEST_SESSION/report/index.html"
```

每筆報告包含：

- 溫度
- 面板時間
- 面板日期
- 濕度
- 時間／日期切換過渡幀數
- 有效畫面不足原因
- 辨識可信度分數
- 當次最佳辨識圖片

可信度分數不是以人工真值計算的正式 Accuracy；沒有人工標註正確答案時，只能表示多幀一致、欄位完整、畫質與面板追蹤的綜合可信程度。

## 5. 面板角度與位置追蹤順序

每一張畫面依序使用：

```text
→ ORB 參考影像配準
→ 自動矩形輪廓
→ 校正時固定四角 fallback
```
