# -*- coding: utf-8 -*-
from __future__ import print_function

import csv
import datetime
import html
import json
import os
from collections import Counter


def _parse_bool(value):
    return str(value).strip().lower() in ("true", "1", "yes", "y")


def _to_float(value):
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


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


def _summary(values):
    valid = [v for v in values if v is not None]
    if not valid:
        return {"count": 0, "min": None, "max": None, "avg": None, "latest": None}
    return {
        "count": len(valid),
        "min": min(valid),
        "max": max(valid),
        "avg": sum(valid) / float(len(valid)),
        "latest": valid[-1],
    }


def _fmt_number(value, digits=1):
    if value is None:
        return "—"
    return ("{:,.%df}" % digits).format(value)


def _safe(value):
    if value is None or value == "":
        return "—"
    return html.escape(str(value))


def _write_text_report(path, data):
    with open(path, "w") as handle:
        handle.write("Jetson LCD 持續監測報告\n")
        handle.write("=" * 42 + "\n")
        handle.write("開始時間：{}\n".format(data["start_text"]))
        handle.write("結束時間：{}\n".format(data["end_text"]))
        handle.write("監測筆數：{}\n".format(data["total"]))
        handle.write("成功筆數：{}\n".format(data["accepted"]))
        handle.write("失敗筆數：{}\n".format(data["rejected"]))
        handle.write("成功率：{:.2f}%\n".format(data["success_rate"]))
        handle.write("\n溫度（°C）\n")
        handle.write("  最新：{}\n".format(_fmt_number(data["temperature"]["latest"], 1)))
        handle.write("  平均：{}\n".format(_fmt_number(data["temperature"]["avg"], 1)))
        handle.write("  最低：{}\n".format(_fmt_number(data["temperature"]["min"], 1)))
        handle.write("  最高：{}\n".format(_fmt_number(data["temperature"]["max"], 1)))
        handle.write("\n濕度（%）\n")
        handle.write("  最新：{}\n".format(_fmt_number(data["humidity"]["latest"], 0)))
        handle.write("  平均：{}\n".format(_fmt_number(data["humidity"]["avg"], 1)))
        handle.write("  最低：{}\n".format(_fmt_number(data["humidity"]["min"], 0)))
        handle.write("  最高：{}\n".format(_fmt_number(data["humidity"]["max"], 0)))
        handle.write("\n最後辨識面板時間：{}\n".format(data["latest_clock"] or "—"))
        handle.write("\n失敗原因統計：\n")
        if data["reason_counts"]:
            for reason, count in data["reason_counts"]:
                handle.write("  {}：{} 次\n".format(reason, count))
        else:
            handle.write("  無\n")
        handle.write("\n完整原始資料：{}\n".format(data["csv_path"]))


def _write_html_report(path, data):
    reason_rows = "".join(
        "<tr><td>{}</td><td>{}</td></tr>".format(_safe(reason), count)
        for reason, count in data["reason_counts"]
    ) or '<tr><td colspan="2">無</td></tr>'

    record_rows = []
    for row in data["rows"]:
        accepted = _parse_bool(row.get("accepted"))
        css = "ok" if accepted else "bad"
        record_rows.append(
            "<tr class=\"{}\"><td>{}</td><td>{}</td><td>{}</td><td>{}</td>"
            "<td>{}</td><td>{}</td><td>{}/{}</td></tr>".format(
                css,
                _safe(row.get("timestamp")),
                "成功" if accepted else "失敗",
                _safe(row.get("temperature_c")),
                _safe(row.get("clock")),
                _safe(row.get("humidity_pct")),
                _safe(row.get("reason")),
                _safe(row.get("valid_frames")),
                _safe(row.get("total_frames")),
            )
        )

    html_text = """<!doctype html>
<html lang=\"zh-Hant\">
<head>
<meta charset=\"utf-8\">
<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
<title>Jetson LCD 持續監測報告</title>
<style>
body {{ font-family: Arial, \"Noto Sans CJK TC\", sans-serif; margin: 24px; color: #222; }}
h1, h2 {{ margin-bottom: 8px; }}
.meta {{ color: #555; margin-bottom: 20px; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 12px; margin: 18px 0; }}
.card {{ border: 1px solid #ddd; border-radius: 8px; padding: 14px; min-width: 150px; background: #fafafa; }}
.big {{ font-size: 28px; font-weight: bold; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0 28px; }}
th, td {{ border: 1px solid #ddd; padding: 7px 8px; text-align: left; }}
th {{ background: #f0f0f0; position: sticky; top: 0; }}
tr.bad {{ background: #fff2f2; }}
tr.ok {{ background: #f4fff4; }}
.note {{ color: #666; font-size: 14px; }}
</style>
</head>
<body>
<h1>Jetson LCD 持續監測報告</h1>
<div class=\"meta\">開始：{start}　結束：{end}</div>
<div class=\"cards\">
  <div class=\"card\"><div>總筆數</div><div class=\"big\">{total}</div></div>
  <div class=\"card\"><div>成功筆數</div><div class=\"big\">{accepted}</div></div>
  <div class=\"card\"><div>失敗筆數</div><div class=\"big\">{rejected}</div></div>
  <div class=\"card\"><div>成功率</div><div class=\"big\">{success_rate:.2f}%</div></div>
</div>
<h2>數值摘要</h2>
<table>
<tr><th>欄位</th><th>最新</th><th>平均</th><th>最低</th><th>最高</th><th>有效筆數</th></tr>
<tr><td>溫度（°C）</td><td>{t_latest}</td><td>{t_avg}</td><td>{t_min}</td><td>{t_max}</td><td>{t_count}</td></tr>
<tr><td>濕度（%）</td><td>{h_latest}</td><td>{h_avg}</td><td>{h_min}</td><td>{h_max}</td><td>{h_count}</td></tr>
<tr><td>面板時間</td><td>{latest_clock}</td><td colspan=\"4\">—</td></tr>
</table>
<h2>失敗原因</h2>
<table><tr><th>原因</th><th>次數</th></tr>{reason_rows}</table>
<h2>完整紀錄</h2>
<table>
<tr><th>系統時間</th><th>狀態</th><th>溫度</th><th>面板時間</th><th>濕度</th><th>原因</th><th>有效幀/總幀</th></tr>
{record_rows}
</table>
<p class=\"note\">原始 CSV：{csv_path}</p>
</body></html>""".format(
        start=_safe(data["start_text"]),
        end=_safe(data["end_text"]),
        total=data["total"],
        accepted=data["accepted"],
        rejected=data["rejected"],
        success_rate=data["success_rate"],
        t_latest=_fmt_number(data["temperature"]["latest"], 1),
        t_avg=_fmt_number(data["temperature"]["avg"], 1),
        t_min=_fmt_number(data["temperature"]["min"], 1),
        t_max=_fmt_number(data["temperature"]["max"], 1),
        t_count=data["temperature"]["count"],
        h_latest=_fmt_number(data["humidity"]["latest"], 0),
        h_avg=_fmt_number(data["humidity"]["avg"], 1),
        h_min=_fmt_number(data["humidity"]["min"], 0),
        h_max=_fmt_number(data["humidity"]["max"], 0),
        h_count=data["humidity"]["count"],
        latest_clock=_safe(data["latest_clock"]),
        reason_rows=reason_rows,
        record_rows="".join(record_rows),
        csv_path=_safe(data["csv_path"]),
    )
    with open(path, "w") as handle:
        handle.write(html_text)


def generate_report(csv_path="output/readings.csv", output_dir="output/reports", start_time=None):
    if not os.path.exists(csv_path):
        raise IOError("找不到監測資料：{}".format(csv_path))

    start_dt = _parse_time(start_time) if start_time else None
    rows = []
    with open(csv_path, "r") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            row_dt = _parse_time(row.get("timestamp"))
            if start_dt is not None and row_dt is not None and row_dt < start_dt:
                continue
            rows.append(row)

    now = datetime.datetime.now()
    first_dt = _parse_time(rows[0].get("timestamp")) if rows else start_dt
    last_dt = _parse_time(rows[-1].get("timestamp")) if rows else now

    accepted_rows = [row for row in rows if _parse_bool(row.get("accepted"))]
    rejected_rows = [row for row in rows if not _parse_bool(row.get("accepted"))]
    temperatures = [_to_float(row.get("temperature_c")) for row in accepted_rows]
    humidities = [_to_float(row.get("humidity_pct")) for row in accepted_rows]
    clocks = [row.get("clock") for row in accepted_rows if row.get("clock")]

    reason_counter = Counter()
    for row in rejected_rows:
        reason = row.get("reason") or "未提供原因"
        reason_counter[reason] += 1

    total = len(rows)
    accepted = len(accepted_rows)
    data = {
        "rows": rows,
        "total": total,
        "accepted": accepted,
        "rejected": len(rejected_rows),
        "success_rate": (accepted * 100.0 / total) if total else 0.0,
        "temperature": _summary(temperatures),
        "humidity": _summary(humidities),
        "latest_clock": clocks[-1] if clocks else None,
        "reason_counts": reason_counter.most_common(),
        "start_text": first_dt.strftime("%Y-%m-%d %H:%M:%S") if first_dt else "—",
        "end_text": last_dt.strftime("%Y-%m-%d %H:%M:%S") if last_dt else "—",
        "csv_path": os.path.abspath(csv_path),
    }

    if not os.path.isdir(output_dir):
        os.makedirs(output_dir)
    stamp = now.strftime("%Y%m%d_%H%M%S")
    html_path = os.path.join(output_dir, "report_{}.html".format(stamp))
    text_path = os.path.join(output_dir, "report_{}.txt".format(stamp))
    json_path = os.path.join(output_dir, "report_{}.json".format(stamp))

    _write_html_report(html_path, data)
    _write_text_report(text_path, data)
    with open(json_path, "w") as handle:
        json.dump({key: value for key, value in data.items() if key != "rows"}, handle, ensure_ascii=False, indent=2)

    return {
        "html": html_path,
        "text": text_path,
        "json": json_path,
        "records": total,
    }
