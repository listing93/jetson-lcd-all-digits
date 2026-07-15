# -*- coding: utf-8 -*-
from __future__ import print_function

import csv
import datetime
import html
import json
import math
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


def _parse_panel_time(value):
    """Parse a 12-hour panel time such as 3:58 or 12:04."""
    if not value:
        return None
    text = str(value).strip()
    parts = text.split(":")
    if len(parts) != 2:
        return None
    try:
        hour = int(parts[0])
        minute = int(parts[1])
    except (TypeError, ValueError):
        return None
    if not (1 <= hour <= 12 and 0 <= minute <= 59):
        return None
    return hour, minute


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


def _collect_time_points(rows):
    """
    Build a time-continuity series.

    X: elapsed capture time in hours.
    Y: elapsed detected panel time in minutes, unwrapped across 12:59 -> 1:00.

    A correct clock should approximately follow y = 60x. Panel time has only
    one-minute resolution, so an error within about one minute is normal.
    """
    source = []
    for index, row in enumerate(rows):
        capture_dt = _parse_time(row.get("timestamp"))
        panel = _parse_panel_time(row.get("panel_time"))
        if capture_dt is None or panel is None:
            continue
        hour, minute = panel
        raw_minutes = (hour % 12) * 60 + minute
        source.append({
            "row_index": index,
            "capture_dt": capture_dt,
            "capture_text": row.get("timestamp") or capture_dt.isoformat(),
            "panel_text": "{}:{:02d}".format(hour, minute),
            "hour": hour,
            "minute": minute,
            "raw_minutes": raw_minutes,
            "accepted": _parse_bool(row.get("accepted")),
        })

    source.sort(key=lambda item: item["capture_dt"])
    if not source:
        return []

    first_capture = source[0]["capture_dt"]
    previous_unwrapped = None
    first_unwrapped = None
    points = []

    for item in source:
        elapsed_minutes = max(
            0.0,
            (item["capture_dt"] - first_capture).total_seconds() / 60.0,
        )
        raw = float(item["raw_minutes"])

        if previous_unwrapped is None:
            unwrapped = raw
            first_unwrapped = unwrapped
        else:
            target = first_unwrapped + elapsed_minutes
            cycle_guess = int(round((target - raw) / 720.0))
            candidates = [raw + 720.0 * (cycle_guess + offset) for offset in (-1, 0, 1)]
            unwrapped = min(candidates, key=lambda value: abs(value - target))

        detected_elapsed = unwrapped - first_unwrapped
        expected_elapsed = elapsed_minutes
        error_minutes = detected_elapsed - expected_elapsed
        anomaly = abs(error_minutes) > 2.0

        point = dict(item)
        point.update({
            "elapsed_hours": elapsed_minutes / 60.0,
            "expected_elapsed_minutes": expected_elapsed,
            "detected_elapsed_minutes": detected_elapsed,
            "error_minutes": error_minutes,
            "anomaly": anomaly,
        })
        points.append(point)
        previous_unwrapped = unwrapped

    return points


def _time_linearity_summary(points):
    if not points:
        return {
            "available": False,
            "point_count": 0,
            "comparison_count": 0,
            "mean_absolute_error_minutes": None,
            "max_absolute_error_minutes": None,
            "anomaly_count": 0,
            "continuity_score": None,
        }

    comparisons = points[1:]
    if not comparisons:
        return {
            "available": True,
            "point_count": 1,
            "comparison_count": 0,
            "mean_absolute_error_minutes": None,
            "max_absolute_error_minutes": None,
            "anomaly_count": 0,
            "continuity_score": None,
        }

    errors = [abs(item["error_minutes"]) for item in comparisons]
    mae = sum(errors) / float(len(errors))
    max_error = max(errors)
    anomaly_count = sum(1 for item in comparisons if item["anomaly"])
    anomaly_ratio = anomaly_count / float(len(comparisons))

    # This is a continuity score, not ground-truth recognition accuracy.
    score = 100.0 - min(100.0, mae * 18.0 + anomaly_ratio * 45.0)
    return {
        "available": True,
        "point_count": len(points),
        "comparison_count": len(comparisons),
        "mean_absolute_error_minutes": round(mae, 2),
        "max_absolute_error_minutes": round(max_error, 2),
        "anomaly_count": anomaly_count,
        "continuity_score": round(max(0.0, score), 1),
    }


def _nice_number(value):
    if abs(value) >= 100:
        return "{:.0f}".format(value)
    if abs(value) >= 10:
        return "{:.1f}".format(value)
    return "{:.2f}".format(value)


def _time_linearity_svg(points):
    if len(points) < 2:
        return '<div class="chart-empty">至少需要兩筆有效的面板時間，才能繪製時間線性圖。</div>'

    width = 1080
    height = 430
    margin_left = 78
    margin_right = 30
    margin_top = 42
    margin_bottom = 70
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    x_values = [item["elapsed_hours"] for item in points]
    y_detected = [item["detected_elapsed_minutes"] for item in points]
    y_expected = [item["expected_elapsed_minutes"] for item in points]

    x_min = 0.0
    x_max = max(max(x_values), 1.0 / 60.0)
    y_min = min(0.0, min(y_detected), min(y_expected))
    y_max = max(max(y_detected), max(y_expected), 1.0)
    y_pad = max(1.0, (y_max - y_min) * 0.08)
    y_min -= y_pad
    y_max += y_pad

    def sx(value):
        return margin_left + (float(value) - x_min) / (x_max - x_min) * plot_width

    def sy(value):
        return margin_top + (y_max - float(value)) / (y_max - y_min) * plot_height

    elements = []
    elements.append('<svg class="time-chart" viewBox="0 0 {0} {1}" role="img" aria-label="時間線性驗證圖">'.format(width, height))
    elements.append('<rect x="0" y="0" width="{0}" height="{1}" fill="#ffffff" rx="10"/>'.format(width, height))

    x_tick_count = 6
    y_tick_count = 6
    for index in range(x_tick_count + 1):
        value = x_min + (x_max - x_min) * index / float(x_tick_count)
        x = sx(value)
        elements.append('<line x1="{0:.1f}" y1="{1}" x2="{0:.1f}" y2="{2}" stroke="#e6e9ed" stroke-width="1"/>'.format(x, margin_top, margin_top + plot_height))
        elements.append('<text x="{0:.1f}" y="{1}" text-anchor="middle" font-size="12" fill="#555">{2}</text>'.format(x, height - 42, _nice_number(value)))

    for index in range(y_tick_count + 1):
        value = y_min + (y_max - y_min) * index / float(y_tick_count)
        y = sy(value)
        elements.append('<line x1="{0}" y1="{1:.1f}" x2="{2}" y2="{1:.1f}" stroke="#e6e9ed" stroke-width="1"/>'.format(margin_left, y, margin_left + plot_width))
        elements.append('<text x="{0}" y="{1:.1f}" text-anchor="end" dominant-baseline="middle" font-size="12" fill="#555">{2}</text>'.format(margin_left - 10, y, _nice_number(value)))

    elements.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" stroke="#333" stroke-width="1.5"/>'.format(margin_left, margin_top + plot_height, margin_left + plot_width))
    elements.append('<line x1="{0}" y1="{1}" x2="{0}" y2="{2}" stroke="#333" stroke-width="1.5"/>'.format(margin_left, margin_top, margin_top + plot_height))

    expected_points = " ".join("{:.1f},{:.1f}".format(sx(item["elapsed_hours"]), sy(item["expected_elapsed_minutes"])) for item in points)
    detected_points = " ".join("{:.1f},{:.1f}".format(sx(item["elapsed_hours"]), sy(item["detected_elapsed_minutes"])) for item in points)
    elements.append('<polyline points="{0}" fill="none" stroke="#777" stroke-width="2.2" stroke-dasharray="8 6"/>'.format(expected_points))
    elements.append('<polyline points="{0}" fill="none" stroke="#1976d2" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>'.format(detected_points))

    for item in points:
        x = sx(item["elapsed_hours"])
        y = sy(item["detected_elapsed_minutes"])
        color = "#c62828" if item["anomaly"] else "#1976d2"
        radius = 5.5 if item["anomaly"] else 4.2
        title = (
            "拍攝 {capture}｜面板 {panel}｜經過 {hours:.3f} 小時｜"
            "偵測 {detected:.2f} 分｜理想 {expected:.2f} 分｜誤差 {error:+.2f} 分"
        ).format(
            capture=item["capture_text"],
            panel=item["panel_text"],
            hours=item["elapsed_hours"],
            detected=item["detected_elapsed_minutes"],
            expected=item["expected_elapsed_minutes"],
            error=item["error_minutes"],
        )
        elements.append('<circle cx="{0:.1f}" cy="{1:.1f}" r="{2}" fill="{3}" stroke="#fff" stroke-width="1.5"><title>{4}</title></circle>'.format(
            x, y, radius, color, html.escape(title)
        ))
        if item["anomaly"]:
            elements.append('<text x="{0:.1f}" y="{1:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#c62828">{2}</text>'.format(
                x, y - 11, html.escape(item["panel_text"])
            ))

    elements.append('<text x="{0}" y="{1}" text-anchor="middle" font-size="14" font-weight="600" fill="#333">監控經過時間（小時）</text>'.format(margin_left + plot_width / 2.0, height - 12))
    elements.append('<text x="19" y="{0}" transform="rotate(-90 19 {0})" text-anchor="middle" font-size="14" font-weight="600" fill="#333">面板經過時間（分鐘）</text>'.format(margin_top + plot_height / 2.0))

    legend_y = 22
    elements.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" stroke="#1976d2" stroke-width="3"/>'.format(margin_left, legend_y, margin_left + 28))
    elements.append('<text x="{0}" y="{1}" dominant-baseline="middle" font-size="12" fill="#333">實際辨識</text>'.format(margin_left + 36, legend_y))
    elements.append('<line x1="{0}" y1="{1}" x2="{2}" y2="{1}" stroke="#777" stroke-width="2" stroke-dasharray="8 6"/>'.format(margin_left + 145, legend_y, margin_left + 175))
    elements.append('<text x="{0}" y="{1}" dominant-baseline="middle" font-size="12" fill="#333">理想線 y = 60x</text>'.format(margin_left + 183, legend_y))
    elements.append('<circle cx="{0}" cy="{1}" r="5" fill="#c62828"/><text x="{2}" y="{1}" dominant-baseline="middle" font-size="12" fill="#333">誤差超過 2 分鐘</text>'.format(margin_left + 330, legend_y, margin_left + 341))

    elements.append('</svg>')
    return "".join(elements)


def _time_summary_text(summary):
    if not summary.get("available"):
        return "沒有可用的面板時間資料。"
    if summary.get("comparison_count", 0) <= 0:
        return "只有 1 筆可用時間，尚無法檢查線性關係。"
    return (
        "可用時間 {points} 筆；時間連續性分數 {score}/100；"
        "平均絕對誤差 {mae} 分鐘；最大誤差 {max_error} 分鐘；"
        "疑似異常 {anomalies} 點。"
    ).format(
        points=summary.get("point_count", 0),
        score=summary.get("continuity_score", "—"),
        mae=summary.get("mean_absolute_error_minutes", "—"),
        max_error=summary.get("max_absolute_error_minutes", "—"),
        anomalies=summary.get("anomaly_count", 0),
    )


def _write_text_report(path, rows, time_summary):
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("Jetson LCD 監控紀錄\n")
        handle.write("=" * 42 + "\n\n")
        handle.write("注意：報告中的分數是辨識可信度估計，不是以人工真值計算的實際準確率。\n")
        handle.write("時間線性檢查：{}\n\n".format(_time_summary_text(time_summary)))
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


def _write_html_report(path, rows, time_points, time_summary):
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

    chart_svg = _time_linearity_svg(time_points)
    summary_text = _time_summary_text(time_summary)
    continuity_score = time_summary.get("continuity_score")
    if continuity_score is None:
        continuity_score = "—"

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
.chart-card {{ margin: 0 0 20px; padding: 18px; background: white; border-radius: 12px; box-shadow: 0 2px 10px rgba(0,0,0,.08); }}
.chart-card h2 {{ margin: 0 0 6px; }}
.chart-intro {{ margin: 0 0 12px; color: #555; line-height: 1.55; }}
.chart-metrics {{ display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0; }}
.metric {{ min-width: 150px; padding: 10px 12px; background: #f3f5f7; border-radius: 8px; }}
.metric span {{ display: block; color: #666; font-size: 13px; }}
.metric strong {{ display: block; margin-top: 3px; font-size: 22px; }}
.time-chart {{ display: block; width: 100%; height: auto; border: 1px solid #e5e7eb; border-radius: 10px; background: #fff; }}
.chart-empty {{ padding: 50px 20px; text-align: center; color: #666; background: #f7f8fa; border-radius: 10px; }}
.chart-note {{ margin: 10px 0 0; color: #666; line-height: 1.5; font-size: 13px; }}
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
@media (max-width: 820px) {{ .record {{ grid-template-columns: 1fr; }} .chart-metrics {{ display: grid; grid-template-columns: 1fr 1fr; }} }}
</style>
</head>
<body>
<h1>Jetson LCD 監控紀錄</h1>
<div class="disclaimer"><strong>分數說明：</strong>「辨識可信度」不是以人工真值計算的準確率。新增的「時間連續性分數」只檢查面板時間是否按照拍攝經過時間規律前進，也不能單獨證明每個數字都正確。</div>
<section class="chart-card">
  <h2>時間線性驗證圖</h2>
  <p class="chart-intro">X 軸是監控經過的時間（小時），Y 軸是面板時間相對第一筆所經過的分鐘數。正確的時鐘應接近灰色虛線 <strong>y = 60x</strong>；紅點代表與理想時間相差超過 2 分鐘。</p>
  <div class="chart-metrics">
    <div class="metric"><span>可用時間資料</span><strong>{point_count} 筆</strong></div>
    <div class="metric"><span>時間連續性分數</span><strong>{continuity_score}/100</strong></div>
    <div class="metric"><span>平均絕對誤差</span><strong>{mae} 分</strong></div>
    <div class="metric"><span>疑似異常</span><strong>{anomalies} 點</strong></div>
  </div>
  {chart_svg}
  <p class="chart-note">{summary_text} 面板時間只顯示到「分鐘」，因此約 0～1 分鐘的小誤差屬正常量化誤差。12:59 → 1:00 會自動展開，不會造成折線倒退。</p>
</section>
{cards}
</body>
</html>""".format(
        point_count=_safe(time_summary.get("point_count", 0)),
        continuity_score=_safe(continuity_score),
        mae=_safe(time_summary.get("mean_absolute_error_minutes") if time_summary.get("mean_absolute_error_minutes") is not None else "—"),
        anomalies=_safe(time_summary.get("anomaly_count", 0)),
        chart_svg=chart_svg,
        summary_text=_safe(summary_text),
        cards="".join(cards) or "<p>沒有監控紀錄。</p>",
    )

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

    time_points = _collect_time_points(rows)
    time_summary = _time_linearity_summary(time_points)

    html_path = os.path.join(output_dir, "index.html")
    text_path = os.path.join(output_dir, "report.txt")
    json_path = os.path.join(output_dir, "report.json")
    time_json_path = os.path.join(output_dir, "time_linearity.json")

    _write_html_report(html_path, rows, time_points, time_summary)
    _write_text_report(text_path, rows, time_summary)
    with open(json_path, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)
    with open(time_json_path, "w", encoding="utf-8") as handle:
        json.dump({
            "summary": time_summary,
            "points": [{
                "capture_time": item["capture_text"],
                "panel_time": item["panel_text"],
                "elapsed_hours": round(item["elapsed_hours"], 6),
                "detected_elapsed_minutes": round(item["detected_elapsed_minutes"], 3),
                "expected_elapsed_minutes": round(item["expected_elapsed_minutes"], 3),
                "error_minutes": round(item["error_minutes"], 3),
                "anomaly": item["anomaly"],
            } for item in time_points],
        }, handle, ensure_ascii=False, indent=2)

    return {
        "html": html_path,
        "text": text_path,
        "json": json_path,
        "time_json": time_json_path,
        "records": len(rows),
    }
