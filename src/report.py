# -*- coding: utf-8 -*-
from __future__ import print_function

import csv
import datetime
import html
import json
import os
import shutil


def _parse_bool(value):
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def _parse_time(value):
    if not value:
        return None
    value = str(value).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.datetime.strptime(value, fmt)
        except ValueError:
            pass
    return None


def _safe(value):
    if value is None or value == "":
        return "—"
    return html.escape(str(value))


def _has_value(value):
    return value is not None and str(value).strip() != ""


def _json_value(value, default):
    if value is None or value == "":
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _status(row):
    if _parse_bool(row.get("accepted")):
        return "已接受", "ok"
    if any(_has_value(row.get(name)) for name in ("temperature_c", "panel_time", "humidity_pct")):
        return "參考值", "reference"
    return "未辨識", "bad"


def _copy_image(source, images_dir, index):
    if not source:
        return None
    source = os.path.abspath(source)
    if not os.path.exists(source):
        return None
    extension = os.path.splitext(source)[1].lower() or ".jpg"
    name = "record_{:04d}{}".format(index, extension)
    destination = os.path.join(images_dir, name)
    shutil.copy2(source, destination)
    return os.path.join("images", name).replace(os.sep, "/")


def _score_class(score):
    try:
        value = float(score)
    except (TypeError, ValueError):
        value = 0.0
    if value >= 90.0:
        return "score-high"
    if value >= 75.0:
        return "score-mid-high"
    if value >= 60.0:
        return "score-mid"
    return "score-low"


def _reason_lines(row):
    details = _json_value(row.get("reason_details"), [])
    if not details and row.get("reason_summary"):
        details = [item.strip() for item in str(row.get("reason_summary")).split("；") if item.strip()]
    if not details and row.get("reason"):
        details = [row.get("reason")]
    return details


def _component_text(row):
    components = _json_value(row.get("score_components"), {})
    labels = [
        ("agreement", "多幀一致"),
        ("field_completeness", "欄位完整"),
        ("readable_frames", "可讀畫面"),
        ("quality_pass", "畫質通過"),
        ("valid_frames", "正式有效"),
        ("panel_tracking", "面板追蹤"),
    ]
    parts = []
    for key, label in labels:
        if key in components:
            try:
                parts.append("{} {:.0f}%".format(label, float(components[key])))
            except (TypeError, ValueError):
                pass
    return "、".join(parts) or "—"


def _write_text_report(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Jetson LCD 監控紀錄\n")
        handle.write("=" * 42 + "\n\n")
        handle.write("注意：報告中的分數是辨識可信度估計，不是以人工真值計算的實際準確率。\n\n")
        for index, row in enumerate(rows, 1):
            status, _ = _status(row)
            reasons = _reason_lines(row)
            handle.write("第 {} 筆\n".format(index))
            handle.write("拍攝時間：{}\n".format(row.get("timestamp") or "—"))
            handle.write("溫度：{} °C\n".format(row.get("temperature_c") or "—"))
            handle.write("面板時間：{}\n".format(row.get("panel_time") or "—"))
            handle.write("濕度：{} %\n".format(row.get("humidity_pct") or "—"))
            handle.write("無效時間畫面：{} 張\n".format(row.get("transition_frames") or "0"))
            handle.write("冒號亮起／熄滅：{}／{} 張（不影響時間判讀）\n".format(
                row.get("colon_on_frames") or "0",
                row.get("colon_off_frames") or "0",
            ))
            handle.write("狀態：{}\n".format(status))
            handle.write("辨識可信度：{} / 100（{}）\n".format(
                row.get("confidence_score") or "0",
                row.get("confidence_level") or "低",
            ))
            handle.write("評分依據：{}\n".format(_component_text(row)))
            handle.write("未通過原因：\n")
            for reason in reasons:
                handle.write("  - {}\n".format(reason))
            handle.write("主要圖片：{}\n\n".format(row.get("report_image") or "—"))


def _write_html_report(path, rows):
    cards = []
    for row in rows:
        status_text, status_class = _status(row)
        image_html = '<div class="no-image">沒有保存圖片</div>'
        if row.get("report_image"):
            image_html = (
                '<a href="{0}" target="_blank">'
                '<img src="{0}" alt="主要辨識圖片"></a>'
            ).format(_safe(row.get("report_image")))

        reasons = _reason_lines(row)
        if reasons:
            reason_html = "<ul>{}</ul>".format("".join(
                "<li>{}</li>".format(_safe(item)) for item in reasons
            ))
        else:
            reason_html = "<div>沒有紀錄失敗原因。</div>"

        score = row.get("confidence_score") or "0"
        score_level = row.get("confidence_level") or "低"
        score_class = _score_class(score)
        component_text = _component_text(row)

        note = ""
        if status_class == "reference":
            note = '<div class="note">數字已讀出，但沒有通過有效畫面門檻，因此列為參考值。</div>'
        elif status_class == "bad":
            note = '<div class="note">本次沒有可用的完整欄位值。</div>'

        cards.append("""
<section class="record">
  <div class="fields">
    <div class="time">拍攝時間：{timestamp}</div>
    <div class="badge {status_class}">{status}</div>
    <div class="value"><span>溫度</span><strong>{temperature}</strong><small>°C</small></div>
    <div class="value"><span>面板時間</span><strong>{panel_time}</strong></div>
    <div class="value"><span>濕度</span><strong>{humidity}</strong><small>%</small></div>
    <div class="value"><span>無效時間幀</span><strong>{transition_frames}</strong><small>張</small></div>
    <div class="value"><span>冒號亮／滅</span><strong>{colon_on_frames}/{colon_off_frames}</strong><small>張</small></div>
    <div class="score-box {score_class}">
      <div class="score-title">辨識可信度</div>
      <div class="score-number">{score}<small>/100</small></div>
      <div class="score-level">{score_level}</div>
      <div class="score-components">{components}</div>
    </div>
    <div class="reason-box">
      <h3>有效畫面不足／未通過原因</h3>
      {reasons}
    </div>
    {note}
  </div>
  <div class="photo">{image}</div>
</section>
""".format(
            timestamp=_safe(row.get("timestamp")),
            status_class=status_class,
            status=status_text,
            temperature=_safe(row.get("temperature_c")),
            panel_time=_safe(row.get("panel_time")),
            humidity=_safe(row.get("humidity_pct")),
            transition_frames=_safe(row.get("transition_frames") or "0"),
            colon_on_frames=_safe(row.get("colon_on_frames") or "0"),
            colon_off_frames=_safe(row.get("colon_off_frames") or "0"),
            score_class=score_class,
            score=_safe(score),
            score_level=_safe(score_level),
            components=_safe(component_text),
            reasons=reason_html,
            note=note,
            image=image_html,
        ))

    html_text = """<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Jetson LCD 監控紀錄</title>
<style>
body {{ font-family: Arial, "Noto Sans CJK TC", sans-serif; margin: 20px; color: #222; background: #f5f6f8; }}
h1 {{ margin: 0 0 8px; }}
.disclaimer {{ margin: 0 0 20px; padding: 12px 14px; background: #fff7d6; border-left: 4px solid #d8a600; line-height: 1.55; }}
.record {{ display: grid; grid-template-columns: minmax(300px, 0.85fr) minmax(360px, 1.15fr); gap: 18px; margin: 0 0 20px; padding: 18px; background: white; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,.08); }}
.fields {{ position: relative; }}
.time {{ color: #555; margin: 0 0 12px; }}
.badge {{ display: inline-block; padding: 5px 9px; border-radius: 999px; margin-bottom: 12px; font-size: 14px; }}
.badge.ok {{ background: #dff5e4; color: #19692c; }}
.badge.reference {{ background: #fff2c7; color: #725400; }}
.badge.bad {{ background: #f8dddd; color: #861f1f; }}
.value {{ display: flex; align-items: baseline; gap: 8px; padding: 9px 0; border-bottom: 1px solid #eee; }}
.value span {{ width: 82px; color: #555; }}
.value strong {{ font-size: 28px; }}
.value small {{ font-size: 16px; }}
.score-box {{ margin-top: 16px; padding: 14px; border-radius: 10px; background: #f3f5f7; }}
.score-title {{ font-size: 14px; color: #555; }}
.score-number {{ font-size: 38px; font-weight: 700; line-height: 1.15; }}
.score-number small {{ font-size: 16px; font-weight: 400; }}
.score-level {{ display: inline-block; margin-top: 4px; padding: 3px 8px; border-radius: 999px; font-size: 13px; background: rgba(255,255,255,.65); }}
.score-components {{ margin-top: 8px; color: #555; line-height: 1.5; font-size: 13px; }}
.score-high {{ background: #e0f5e5; color: #135e28; }}
.score-mid-high {{ background: #e7f1ff; color: #1d4f91; }}
.score-mid {{ background: #fff2c7; color: #725400; }}
.score-low {{ background: #f8dddd; color: #861f1f; }}
.reason-box {{ margin-top: 16px; padding: 12px 14px; background: #fafafa; border: 1px solid #e8e8e8; border-radius: 10px; }}
.reason-box h3 {{ margin: 0 0 8px; font-size: 16px; }}
.reason-box ul {{ margin: 0; padding-left: 20px; line-height: 1.55; }}
.note {{ color: #666; margin-top: 14px; line-height: 1.5; }}
.photo img {{ display: block; width: 100%; height: auto; max-height: 560px; object-fit: contain; background: #111; border-radius: 8px; }}
.no-image {{ height: 240px; display: grid; place-items: center; color: #777; background: #eee; border-radius: 8px; }}
@media (max-width: 820px) {{ .record {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<h1>Jetson LCD 監控紀錄</h1>
<div class="disclaimer"><strong>分數說明：</strong>「辨識可信度」依多幀一致率、欄位完整度、可讀畫面比例、畫質通過比例、正式有效畫面比例與面板追蹤比例估算；沒有人工標註真值時，不能把它視為真正的準確率。時間冒號會閃爍，亮或滅都不影響 HH:MM 判讀。</div>
{cards}
</body>
</html>""".format(cards="".join(cards) or "<p>沒有監控紀錄。</p>")

    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html_text)


def generate_report(csv_path="output/readings.csv", output_dir="output/reports", start_time=None):
    if not os.path.exists(csv_path):
        raise IOError("找不到監測資料：{}".format(csv_path))

    start_dt = _parse_time(start_time) if start_time else None
    rows = []
    with open(csv_path, "r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_dt = _parse_time(row.get("timestamp"))
            if start_dt is not None and row_dt is not None and row_dt < start_dt:
                continue
            rows.append(row)

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    images_dir = os.path.join(output_dir, "images")
    if not os.path.isdir(images_dir):
        os.makedirs(images_dir)

    for index, row in enumerate(rows, 1):
        row["report_image"] = _copy_image(row.get("image_path"), images_dir, index)

    html_path = os.path.join(output_dir, "index.html")
    text_path = os.path.join(output_dir, "report.txt")
    json_path = os.path.join(output_dir, "report.json")

    _write_html_report(html_path, rows)
    _write_text_report(text_path, rows)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)

    return {
        "html": html_path,
        "text": text_path,
        "json": json_path,
        "records": len(rows),
    }
