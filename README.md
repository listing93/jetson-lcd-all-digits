# Jetson Nano LCD Reader v2

適用環境：Jetson Nano B01 4GB、JetPack 4.x、Ubuntu 18.04、Python 3.6、OpenCV 3.2。

這一版改善三件事：

1. 校正時只框「溫度、左下四位顯示、濕度」三個完整欄位，程式自動產生數字格，減少九次人工框選誤差。
2. 校正後保存參考影像，執行時先用 ORB + Homography 重新追蹤面板，Camera 輕微位移、旋轉或角度改變時，不會立即失去全部 ROI。
3. 左下四位顯示先讀成原始四位數，再利用冒號、多幀切換與 Jetson 日期時間輔助，分開輸出「面板時間」和「面板日期」。

> ORB 可處理中等程度的移動和透視變化，但不是任意角度。大幅移動、嚴重遮擋或畫面特徵太少時，仍建議固定 Camera，或在 LCD 四角貼四個同色定位貼紙並啟用 marker 模式。

## 1. 更新後必須重新校正

舊版 `config/layout.local.json` 是九個手動畫框，不能直接當成新版設定。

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
四角彩色 Marker（若啟用）
→ ORB 參考影像配準
→ 自動矩形輪廓
→ 校正時固定四角 fallback
```

報告若經常顯示使用 `fallback`，代表 ORB 沒有穩定追蹤成功。此時：

- 先固定 Camera 與溫度計。
- 保留完整裝置外框與文字，讓 ORB 有更多固定特徵。
- 不要只讓 Camera 拍到沒有紋理的 LCD 內部。
- 大幅改變 Camera 位置後重新校正。

## 6. 時間與日期的判斷方式

單張先讀出四位數，例如 `0759` 或 `0715`：

- 冒號亮起且數值符合時間：判為時間。
- 冒號未亮、只符合日期：判為日期。
- 同時可能是時間和日期：先標記 ambiguous，不強制猜測。
- burst 中若已看到冒號時間，另一個不同四位數且符合日期，判為日期。
- 仍然模糊時，才用 Jetson 當下日期與時間作為輔助。
- 切換瞬間的殘缺畫面標記為 transition，不參與投票。

預設要求一次 burst 同時取得時間和日期：

```json
"require_both_time_and_date": true
```

只需要其中一種時，可在 `config/layout.local.json` 改為 `false`。

## 7. Windows 修改後推到 GitHub

```powershell
cd "C:\Users\user\Downloads\jetson-lcd-all-digits"
git add .
git commit -m "Update LCD reader v2"
git push
```

Jetson 更新：

```bash
cd ~/jetson-lcd-all-digits
git pull
```

`config/layout.local.json`、`config/reference_frame.jpg` 與校正圖片預設不會 push，因為它們屬於這台 Camera 的本機校正資料。
