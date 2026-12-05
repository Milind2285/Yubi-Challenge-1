"""Static, dependency-free HTML compliance dashboard + JSON artefacts.
All evidence strings are already redacted by the monitor."""
from __future__ import annotations

import html
import json
import os

from .models import AuditResult, Severity
from .rules import CROSS_CALL_RULES, RULES_BY_ID

_SEV_COLOR = {"CRITICAL": "#b42318", "HIGH": "#c4320a", "MEDIUM": "#b54708", "LOW": "#475467", "INFO": "#667085"}


def write_results(results: list[AuditResult], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in results:
            if r.violations or r.error:
                fh.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def _bars(d: dict[str, int], total: int) -> str:
    if not d:
        return "<p class=muted>None</p>"
    mx = max(d.values())
    rows = []
    for k, v in sorted(d.items(), key=lambda kv: -kv[1]):
        rule = RULES_BY_ID.get(k)
        desc = rule.description if rule else CROSS_CALL_RULES.get(k, "")
        sev = (rule.severity.name if rule else "MEDIUM")
        pct = 100 * v / total if total else 0
        rows.append(
            f"<tr><td><b>{html.escape(k)}</b><div class=muted>{html.escape(desc)}</div></td>"
            f"<td><span class=pill style='background:{_SEV_COLOR[sev]}'>{sev}</span></td>"
            f"<td class=num>{v:,}</td><td class=num>{pct:.2f}%</td>"
            f"<td style='width:35%'><div class=bar style='width:{100 * v / mx:.1f}%'></div></td></tr>")
    return ("<table><tr><th>Rule</th><th>Default severity</th><th>Calls</th><th>% of calls</th><th></th></tr>"
            + "".join(rows) + "</table>")


def write_html(path: str, summary: dict, evaluation: dict | None, heldout: dict | None,
               bench: dict | None, results: list[AuditResult], env: dict | None = None,
               stress: dict | None = None) -> None:
    total = summary["calls"]
    cards = [
        ("Calls audited", f"{total:,}"), ("Turns", f"{summary['turns']:,}"),
        ("Calls with HIGH/CRITICAL", f"{summary['calls_with_high_or_critical']:,}"),
        ("Quarantined records", f"{summary['quarantined']:,}"),
        ("Throughput", f"{summary['calls_per_s']:,} calls/s"),
    ]
    if evaluation:
        cards.append(("Recall (dev / held-out)",
                      f"{evaluation['micro_recall']:.3f} / {heldout['micro_recall']:.3f}" if heldout
                      else f"{evaluation['micro_recall']:.3f}"))
    if bench:
        cards.append(("Guard p99 latency", f"{bench['guard']['guard_latency_us']['p99']:.0f} µs"))
    card_html = "".join(f"<div class=card><div class=muted>{html.escape(a)}</div><div class=big>{b}</div></div>"
                        for a, b in cards)

    def eval_table(ev: dict, title: str) -> str:
        rows = "".join(
            f"<tr><td>{k}</td><td class=num>{v['tp']}</td><td class=num>{v['fp']}</td><td class=num>{v['fn']}</td>"
            f"<td class=num>{v['precision']:.3f}</td><td class=num>{v['recall']:.3f}</td>"
            f"<td class=num>[{v['recall_ci95'][0]:.3f}, {v['recall_ci95'][1]:.3f}]</td></tr>"
            for k, v in ev["per_rule"].items())
        return (f"<h3>{title}</h3><p>micro P={ev['micro_precision']:.4f} · R={ev['micro_recall']:.4f} · "
                f"F1={ev['micro_f1']:.4f} · clean-call false-alarm rate={ev['clean_call_false_alarm_rate']}</p>"
                "<table><tr><th>Rule</th><th>TP</th><th>FP</th><th>FN</th><th>Precision</th><th>Recall</th>"
                f"<th>Recall 95% CI</th></tr>{rows}</table>")

    worst = sorted((r for r in results if r.violations),
                   key=lambda r: (-int(r.max_severity or 0), r.call_id))[:30]
    sample_rows = []
    for r in worst:
        for v in r.violations:
            if v.severity >= Severity.HIGH:
                sample_rows.append(
                    f"<tr><td>{html.escape(r.call_id)}</td><td>{v.turn_index}</td><td>{v.rule_id}</td>"
                    f"<td><span class=pill style='background:{_SEV_COLOR[v.severity.name]}'>{v.severity.name}</span></td>"
                    f"<td>{html.escape(v.message)}</td><td class=ev>{html.escape(v.evidence)}</td></tr>")
    quarantined = [r for r in results if r.error][:10]
    q_rows = "".join(f"<tr><td>{html.escape(r.call_id)}</td><td>{html.escape(r.error or '')}</td></tr>"
                     for r in quarantined)
    bench_html = ""
    if bench:
        b, g = bench["batch"], bench["guard"]
        bench_html = (
            "<h2>Performance</h2><table>"
            f"<tr><td>Batch, 1 worker</td><td class=num>{b['single_worker']['calls_per_s']:,} calls/s · "
            f"{b['single_worker']['turns_per_s']:,} turns/s</td></tr>"
            f"<tr><td>Batch, {b['parallel']['workers']} workers</td><td class=num>{b['parallel']['calls_per_s']:,} calls/s "
            f"(×{b['parallel']['speedup']})</td></tr>"
            f"<tr><td>100k calls/day, single core</td><td class=num>{b['daily_100k_audit_minutes_single_core']} min</td></tr>"
            f"<tr><td>Parallel output == sequential output</td><td class=num>{b['parallel_equals_sequential']}</td></tr>"
            f"<tr><td>Guard latency per agent turn (p50 / p95 / p99 / max)</td><td class=num>"
            f"{g['guard_latency_us']['p50']} / {g['guard_latency_us']['p95']} / {g['guard_latency_us']['p99']} / "
            f"{g['guard_latency_us']['max']} µs</td></tr>"
            f"<tr><td>Guard actions</td><td class=num>{html.escape(json.dumps(g['guard_actions']))}</td></tr>"
            "</table>")
    env_html = f"<p class=muted>Environment: {html.escape(json.dumps(env))}</p>" if env else ""
    doc = f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>VoiceGuard compliance report</title>
<style>
body{{font:14px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f7f9;color:#101828}}
main{{max-width:1180px;margin:0 auto;padding:28px}} h1{{margin:0 0 4px}} h2{{margin-top:34px}}
.muted{{color:#667085;font-size:12px}} .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:20px 0}}
.card{{background:#fff;border:1px solid #e4e7ec;border-radius:10px;padding:14px}} .big{{font-size:22px;font-weight:650;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#fff;border:1px solid #e4e7ec;border-radius:10px;overflow:hidden}}
th,td{{padding:7px 10px;border-bottom:1px solid #f0f1f3;text-align:left;vertical-align:top}} th{{background:#f9fafb;font-weight:600}}
.num{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}} .bar{{height:10px;background:#3e63dd;border-radius:5px}}
.pill{{color:#fff;border-radius:999px;padding:1px 8px;font-size:11px;font-weight:600}} .ev{{font-family:ui-monospace,monospace;font-size:12px;color:#344054}}
</style></head><body><main>
<h1>VoiceGuard — AI voice agent compliance report</h1>
<div class=muted>All evidence is PII-redacted at source. Severity ≥ HIGH counts as a policy breach.</div>
<div class=cards>{card_html}</div>
<h2>Violations by rule</h2>{_bars(summary['calls_by_rule'], total)}
{('<h2>Detection quality vs ground truth</h2>' + eval_table(evaluation, 'In-distribution (dev phrasing bank)')) if evaluation else ''}
{eval_table(heldout, 'Out-of-sample (held-out phrasing bank, never tuned on)') if heldout else ''}
{eval_table(stress, 'Stress: held-out bank, 100% of violations adversarially obfuscated') if stress else ''}
{bench_html}
<h2>Highest-severity findings (sample)</h2>
<table><tr><th>Call</th><th>Turn</th><th>Rule</th><th>Severity</th><th>Finding</th><th>Evidence (redacted)</th></tr>
{''.join(sample_rows[:60])}</table>
<h2>Quarantined records</h2><table><tr><th>Record</th><th>Reason</th></tr>{q_rows or '<tr><td colspan=2>None</td></tr>'}</table>
{env_html}
</main></body></html>"""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
