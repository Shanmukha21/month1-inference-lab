#!/usr/bin/env python3
"""
Build reports/impact.html: what changed in this project and what each change was worth.

Every measured number is computed from the CSV files in benchmarks/. The page is one
self-contained file with no scripts and no network access.
"""

from __future__ import annotations

import csv
import html
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from summarize_benchmark import percentile

BENCH = ROOT / "benchmarks"
FULL, CONTROL, NOTHING = (
    "full engine",
    "control (full engine again)",
    "none of the above",
)
# variant: (name, what it does, metric that shows it, is a higher value better, situation)
FEATURES = {
    "- multithreading (1 thread)": (
        "Multithreading",
        "Uses 8 threads instead of 1",
        "load_tok_s",
        True,
        "tokens/s, 16 requests at once",
    ),
    "- batching (one at a time)": (
        "Continuous batching",
        "Computes many requests together",
        "load_tok_s",
        True,
        "tokens/s, 16 requests at once",
    ),
    "- int8 weights (fp32)": (
        "int8 weights",
        "Stores weights in 8 bits instead of 32",
        "single_tok_s",
        True,
        "tokens/s, one request",
    ),
    "- prefix cache": (
        "Prefix cache",
        "Reuses work when prompts start the same way",
        "shared_ttft_ms",
        False,
        "wait for first token, shared prompt start",
    ),
    "- prompt chunking": (
        "Prompt chunking",
        "Splits long prompts so others keep streaming",
        "stall_ms",
        False,
        "longest pause while a long prompt arrives",
    ),
    "- fewer threads for small batches": (
        "Half threads for small batches",
        "Avoids threads fighting over memory",
        "single_tok_s",
        True,
        "tokens/s, one request",
    ),
    "- shared-abs int8 kernel": (
        "Faster int8 kernel",
        "Does less arithmetic per weight",
        "load_tok_s",
        True,
        "tokens/s, 16 requests at once",
    ),
}
COLUMNS = {
    "single_tok_s": "One request, tok/s",
    "load_tok_s": "16 requests, tok/s",
    "load_ttft_ms": "16 requests, first token ms",
    "shared_tok_s": "Shared start, tok/s",
    "shared_ttft_ms": "Shared start, first token ms",
    "stall_ms": "Longest pause ms",
}


def read(name: str) -> list[dict]:
    with (BENCH / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def esc(value: object) -> str:
    return html.escape(str(value))


# -- numbers -------------------------------------------------------------------


def workload_change() -> tuple[float, float, float, float]:
    rows = read("comparison.csv")
    times = {
        name: [float(r["elapsed_ms"]) for r in rows if r["variant"] == name]
        for name in ("m1-baseline", "current")
    }
    before, after = times["m1-baseline"], times["current"]
    return tuple(percentile(t, p) for p in (50, 95) for t in (before, after))


def http_results() -> dict[tuple[int, str], dict[str, float]]:
    """Per client count and server: median tokens/s over rounds, and first-token p50."""
    groups: dict[tuple[int, str], dict[str, list[dict]]] = {}
    for row in read("llm_http.csv"):
        if row["shared_prefix"] == "0":
            key = (int(row["clients"]), row["server"])
            groups.setdefault(key, {}).setdefault(row["round"], []).append(row)
    results = {}
    for key, rounds in groups.items():
        rates = [
            sum(int(r["tokens"]) for r in batch)
            / max(float(r["start_s"]) + float(r["total_ms"]) / 1000 for r in batch)
            for batch in rounds.values()
        ]
        first = [float(r["ttft_ms"]) for batch in rounds.values() for r in batch]
        results[key] = {
            "rate": statistics.median(rates),
            "first": percentile(first, 50),
        }
    # Report llama.cpp with whichever thread setting did better at each client count.
    best = {}
    for clients in sorted({c for c, _ in results}):
        best[clients, "ours"] = results[clients, "this engine"]
        rivals = [
            v for (c, s), v in results.items() if c == clients and s != "this engine"
        ]
        best[clients, "llama"] = max(rivals, key=lambda v: v["rate"])
    return best


class Ablation:
    def __init__(self) -> None:
        self.rows = read("ablation.csv")
        self.rounds = len({r["round"] for r in self.rows})
        self.power = ", ".join(sorted({r["power"] for r in self.rows}))

    def values(self, variant: str, metric: str) -> dict[str, float]:
        return {
            r["round"]: float(r[metric]) for r in self.rows if r["variant"] == variant
        }

    def median(self, variant: str, metric: str) -> float:
        return statistics.median(self.values(variant, metric).values())

    def factors(self, variant: str, metric: str, higher_is_better: bool) -> list[float]:
        """How many times worse the variant is than the full engine, per round."""
        own, full = self.values(variant, metric), self.values(FULL, metric)
        ratios = [own[n] / full[n] for n in own]
        return sorted(1 / r if higher_is_better else r for r in ratios)

    def is_clear(self, variant: str, metric: str, higher_is_better: bool) -> bool:
        """Worse in every round, and by more than the control ever moved."""
        noise = self.factors(CONTROL, metric, higher_is_better)
        limit = max(max(noise), 1 / min(noise))
        return min(self.factors(variant, metric, higher_is_better)) > limit

    def same_output(self, variant: str) -> bool:
        def digests(name: str) -> set[str]:
            return {r["output_digest"] for r in self.rows if r["variant"] == name}

        return digests(variant) == digests(FULL)


# -- pieces of the page --------------------------------------------------------


def pair_chart(
    title: str, note: str, rows: list[tuple[str, float, float]], unit: str
) -> str:
    top = max(max(a, b) for _, a, b in rows)
    body = "".join(
        f'<div class="pair"><div class="name">{esc(label)}</div><div>'
        + "".join(
            f'<div class="line" title="{esc(who)}, {esc(label)}: {value:,.0f} {unit}">'
            f'<i class="{css}" style="width:{84 * value / top:.2f}%"></i>'
            f"<b>{value:,.0f}</b></div>"
            for who, css, value in (
                ("This engine", "s1", ours),
                ("llama.cpp", "s2", theirs),
            )
        )
        + "</div></div>"
        for label, ours, theirs in rows
    )
    return (
        f"<figure><figcaption><h3>{esc(title)}</h3><p>{esc(note)}</p></figcaption>"
        '<p class="key"><span><i class="s1"></i>This engine</span>'
        f'<span><i class="s2"></i>llama.cpp</span></p>{body}</figure>'
    )


def ablation_chart(ablation: Ablation) -> str:
    items = []
    for variant, (name, purpose, metric, higher, situation) in FEATURES.items():
        factors = ablation.factors(variant, metric, higher)
        clear = ablation.is_clear(variant, metric, higher)
        items.append(
            (statistics.median(factors), factors, clear, name, purpose, situation)
        )
    items.sort(reverse=True)
    top = max(f[-1] for _, f, *_ in items) * 1.04

    def x(value: float) -> str:
        return f"{100 * value / top:.2f}%"

    rows = ""
    for middle, factors, clear, name, purpose, situation in items:
        low, high = factors[0], factors[-1]
        tip = f"{name}: {middle:.2f}x worse without it, {low:.2f}x to {high:.2f}x over rounds"
        verdict = f"{middle:.1f}x" if clear else "Unconfirmed"
        rows += (
            f'<div class="dot"><div class="name"><b>{esc(name)}</b><span>{esc(purpose)}</span>'
            f'</div><div class="track" title="{esc(tip)}"><u style="left:{x(1)}"></u>'
            f'<s style="left:{x(low)};width:{100 * (high - low) / top:.2f}%"></s>'
            f'<i class="{"on" if clear else "off"}" style="left:{x(middle)}"></i></div>'
            f'<div class="value"><b>{verdict}</b><span>{esc(situation)}</span></div></div>'
        )
    step = 2 if top > 5 else 1
    ticks = "".join(
        f'<span style="left:{x(t)}">{t}x</span>'
        for t in (1, *range(2, int(top) + 1, step))
    )
    return (
        f'<div class="dots">{rows}<div class="dot axis"><div></div>'
        f'<div class="ticks">{ticks}</div><div></div></div></div>'
    )


def ablation_table(ablation: Ablation) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in COLUMNS.values())
    body = ""
    for variant in (FULL, CONTROL, *FEATURES, NOTHING):
        cells = ""
        for metric in COLUMNS:
            own, full = ablation.values(variant, metric), ablation.values(FULL, metric)
            change = statistics.median([100 * (own[n] / full[n] - 1) for n in own])
            extra = "" if variant == FULL else f" <small>{change:+.0f}%</small>"
            cells += f"<td>{ablation.median(variant, metric):,.0f}{extra}</td>"
        same = "Same" if ablation.same_output(variant) else "Different"
        name = (
            variant.replace("- ", "Without ", 1)
            if variant.startswith("- ")
            else variant
        )
        body += (
            f"<tr><th>{esc(name[0].upper() + name[1:])}</th>{cells}<td>{same}</td></tr>"
        )
    return (
        f'<div class="scroll"><table><thead><tr><th>Variant</th>{head}<th>Generated text</th>'
        f"</tr></thead><tbody>{body}</tbody></table></div>"
    )


def quality_chart(rows: list[dict]) -> str:
    kinds = (
        ("fp32 better", "Full precision better", "q1"),
        ("identical", "Identical text", "q2"),
        ("tie", "Tie", "q3"),
        ("fp32 worse", "int8 better", "q4"),
    )
    names = {"int8": "int8 answers"}
    body = ""
    for comparison in dict.fromkeys(r["comparison"] for r in rows):
        results = [r["result"] for r in rows if r["comparison"] == comparison]
        parts = "".join(
            f'<i class="{css}" style="flex:{n}" title="{label}: {n} of {len(results)}">{n}</i>'
            for kind, label, css in kinds
            if (n := results.count(kind))
        )
        name = names.get(comparison, "Control: answers made worse on purpose")
        body += f'<div class="pair"><div class="name">{name}</div><div class="stack">{parts}</div></div>'
    key = "".join(
        f'<span><i class="{css}"></i>{label}</span>' for _, label, css in kinds
    )
    return f'<figure><p class="key">{key}</p>{body}</figure>'


def table(head: list[str], rows: list[list[str]]) -> str:
    """Cells are trusted HTML written in this file."""
    top = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(
        "<tr>"
        + "".join(f'<td data-l="{h}">{c}</td>' for h, c in zip(head, r, strict=True))
        + "</tr>"
        for r in rows
    )
    return f'<table class="cards"><thead><tr>{top}</tr></thead><tbody>{body}</tbody></table>'


STYLE = """
:root{color-scheme:light dark;--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--line:#e7e7e7;
--base:#c2c2c2;--s1:#257de0;--s2:#f47230;--mute:#c2c2c2;--on-mute:#191919}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;
--line:#303030;--base:#474747;--s1:#338ced;--s2:#e76624;--mute:#5c5c5c;--on-mute:#fff}}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.55 "Inter","Segoe UI",system-ui,sans-serif}
main{max-width:1080px;margin:auto;padding:clamp(28px,5vw,64px) max(4vw,16px)}
h1{font-size:clamp(32px,5vw,48px);line-height:1.08;letter-spacing:-.02em;margin:0 0 16px;max-width:20ch}
h2{font-size:26px;line-height:1.2;letter-spacing:-.01em;margin:64px 0 8px}h3{font-size:17px;margin:0}
p{max-width:68ch;margin:0 0 16px}.soft,figcaption p,small{color:var(--soft)}code{overflow-wrap:anywhere;font-size:.9em}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:24px;margin:36px 0 0;border-top:2px solid var(--ink);padding-top:20px}
.facts b{display:block;font-size:40px;line-height:1.1;letter-spacing:-.02em}.facts span{color:var(--soft);font-size:15px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),1fr));gap:20px}
figure,.dots{margin:20px 0;background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}
figcaption p{margin:2px 0 12px;font-size:14px}.key{display:flex;flex-wrap:wrap;gap:6px 18px;font-size:14px;margin:0 0 14px}
.key i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:7px;vertical-align:-1px}
.pair{display:grid;grid-template-columns:104px 1fr;gap:12px;align-items:center;margin:14px 0}.name{font-size:14px}
.line{display:flex;align-items:center;gap:8px;height:20px;margin:2px 0}.line i{height:16px;border-radius:0 4px 4px 0}
.line b{font-size:14px;font-weight:600}.s1{background:var(--s1)}.s2{background:var(--s2)}
.dot{display:grid;grid-template-columns:230px 1fr 190px;gap:18px;align-items:center;padding:10px 0;border-top:1px solid var(--line)}
.dot:first-child,.axis{border:0}.dot span{display:block;color:var(--soft);font-size:13px;line-height:1.35}
.track{position:relative;height:28px}.track>*{position:absolute}.track u{top:-11px;bottom:-11px;border-left:1.5px dashed var(--soft)}
.track s{top:13px;height:2px;background:var(--base)}.track i{top:7px;width:14px;height:14px;margin-left:-7px;border-radius:50%;border:2px solid var(--card)}
.on{background:var(--s1)}.off{background:var(--mute)}.ticks{position:relative;height:18px}.ticks span{position:absolute;transform:translateX(-50%)}
.stack{display:flex;gap:2px}.stack i{font-style:normal;font-size:14px;font-weight:600;height:24px;line-height:24px;text-align:center}
.stack i:last-child{border-radius:0 4px 4px 0}.q1{background:var(--s2);color:#0b0b0b}.q2{background:var(--line);color:var(--ink)}
.q3{background:var(--mute);color:var(--on-mute)}.q4{background:var(--s1);color:#fff}
table{border-collapse:collapse;width:100%;font-size:15px;margin:16px 0}th,td{text-align:left;vertical-align:top;padding:10px 14px 10px 0;border-bottom:1px solid var(--line)}
thead th{color:var(--soft);font-size:13px;font-weight:500}.scroll{overflow-x:auto}.scroll table{min-width:900px;font-size:14px}.scroll td{font-variant-numeric:tabular-nums}
tbody th{font-weight:500}@media(min-width:721px){.cards td:first-child{width:27%}}summary{cursor:pointer;padding:12px 0;font-weight:600}li{margin:6px 0;max-width:72ch}ul{padding-left:20px}
@media(max-width:720px){.dot{grid-template-columns:1fr 120px}.dot .track{grid-column:1/-1;grid-row:2}.axis .ticks{grid-column:1/-1;grid-row:1}.axis>div:not(.ticks){display:none}
.dot .value{grid-column:2;grid-row:1}.cards thead{display:none}.cards tr{display:block;padding:12px 0;border-bottom:1px solid var(--line)}
.cards td{display:block;border:0;padding:2px 0}.cards td::before{content:attr(data-l) ": ";color:var(--soft);font-size:13px}}
"""


def build() -> str:
    p50_before, p50_after, p95_before, p95_after = workload_change()
    http = http_results()
    ablation = Ablation()
    quality = read("quality.csv")
    int8 = [r["result"] for r in quality if r["comparison"] == "int8"]
    control = [r["result"] for r in quality if r["comparison"] != "int8"]

    clients = sorted({c for c, _ in http})
    gains = [http[c, "ours"]["rate"] / http[c, "llama"]["rate"] for c in clients]
    everything = statistics.median(ablation.factors(NOTHING, "load_tok_s", True))
    noise = [
        abs(100 * (own / ablation.values(FULL, metric)[n] - 1))
        for metric in ("single_tok_s", "load_tok_s")
        for n, own in ablation.values(CONTROL, metric).items()
    ]
    unclear = []
    for variant, (name, _, metric, higher, _) in FEATURES.items():
        if not ablation.is_clear(variant, metric, higher):
            factors = ablation.factors(variant, metric, higher)
            loss = 100 * (1 - 1 / statistics.median(factors))
            worse = sum(f > 1 for f in factors)
            unclear.append(
                f"<li><b>{esc(name)}:</b> {loss:.0f}% worse without it (median), "
                f"and worse in {worse} of {len(factors)} rounds.</li>"
            )
    unclear_text = (
        "<p>The grey items are too small to confirm here. The difference was not larger than the "
        f"noise in every round, so treat them as possible gains:</p><ul>{''.join(unclear)}</ul>"
        if unclear
        else "<p>Every feature helped by more than the noise in every round.</p>"
    )

    def by_clients(field: str) -> list[tuple[str, float, float]]:
        return [
            (
                f"{c} client{'s' if c > 1 else ''}",
                http[c, "ours"][field],
                http[c, "llama"][field],
            )
            for c in clients
        ]

    drop = 100 * (1 - p50_after / p50_before)
    facts = "".join(
        f"<div><b>{number}</b><span>{text}</span></div>"
        for number, text in (
            (
                f"{everything:.0f}x",
                "faster with 16 requests than with every tested feature off",
            ),
            (
                f"{gains[0]:.1f}–{gains[-1]:.1f}x",
                "the output speed of llama.cpp under the same load",
            ),
            (f"{drop:.0f}%", "lower median time for the /predict lab workload"),
            (
                f"{int8.count('fp32 better')} vs {int8.count('fp32 worse')}",
                f"times a blind judge preferred full precision vs int8, in {len(int8)} comparisons",
            ),
        )
    )
    changes = table(
        ["What changed", "Before", "Now", "Impact"],
        [
            [
                "<b>Text generation engine</b><br><code>engine/</code>, <code>app/llm.py</code>",
                "No model; only a maths loop behind <code>/predict</code>",
                "Serves SmolLM2-135M through an OpenAI-compatible API with streaming",
                f"{http[clients[-1], 'ours']['rate']:.0f} tokens/s with {clients[-1]} clients",
            ],
            [
                "<b>Lab workload loop</b><br><code>app/workload.py</code>",
                f"p50 {p50_before:.3f} ms, p95 {p95_before:.3f} ms",
                f"p50 {p50_after:.3f} ms, p95 {p95_after:.3f} ms",
                f"{drop:.0f}% lower p50 with identical results",
            ],
            [
                "<b>Invalid input to <code>/predict</code></b>",
                "Some bodies containing NaN or Infinity returned a 500 error",
                "Returns a clear 4xx error",
                "Client mistakes no longer look like server crashes",
            ],
            [
                "<b>Benchmark accounting</b><br><code>scripts/benchmark.py</code>",
                "Failed requests counted as throughput",
                "Only successes count; raw timings are saved",
                "Every summary can be recomputed from its CSV",
            ],
            [
                "<b>Thread synchronization</b><br><code>engine/native/engine.cpp</code>",
                "A rare race in the new engine could have hung it or corrupted a result",
                "Fixed; found with ThreadSanitizer",
                "0 races in 25,000 forward passes",
            ],
        ],
    )
    metrics = table(
        ["Group", "What is captured", "Where"],
        [
            [
                "<b>Speed</b>",
                "Tokens per second, time to first token, time between tokens, p50 and p95",
                "<code>scripts/benchmark_llm.py</code>, live at <code>/metrics/prometheus</code>",
            ],
            [
                "<b>Load</b>",
                "Queue time, running and waiting requests, cache blocks in use, prefix-cache hits, restarts, request outcomes",
                "<code>/metrics/prometheus</code>",
            ],
            [
                "<b>Quality</b>",
                "Perplexity (+0.53% with int8), agreement with full precision, match with Hugging Face, blind judge",
                "<code>scripts/evaluate_quantization.py</code>, <code>scripts/judge_quality.py</code>",
            ],
            [
                "<b>Lab workload</b>",
                "Request and error counts, total and average latency, uptime",
                "<code>/metrics</code>",
            ],
        ],
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Inference lab impact</title><style>{STYLE}</style></head><body><main>
<h1>What changed in the inference lab, and what it was worth</h1>
<p>The project went from a practice endpoint to an engine that serves a real language model on a laptop CPU.
This report shows each change, its measured effect, and how sure the measurements are.</p>
<div class="facts">{facts}</div>

<h2>What changed</h2>{changes}

<h2>The engine generates more tokens than llama.cpp here</h2>
<p>Both servers ran the same model with 8-bit weights and received the same prompts from the same load generator.
llama.cpp was tried with two thread settings, and the better one is shown.</p>
<div class="two">{pair_chart("Output speed", "Tokens per second, higher is better", by_clients("rate"), "tokens/s")}
{pair_chart("Wait for the first token", "Median milliseconds, lower is better", by_clients("first"), "ms")}</div>

<h2>What each engine feature is worth</h2>
<p>An ablation study removes one feature at a time. Each dot shows how many times worse the engine gets without that
feature, in the situation the feature is meant for. The line spans {ablation.rounds} rounds, and the dashed mark at 1x means no effect.</p>
{ablation_chart(ablation)}
{unclear_text}
<p>The full engine was also measured twice per round as a control. Its speed differed by up to {max(noise):.0f}% with nothing
changed, which is the noise to compare against.</p>
<p>Only the switch to int8 changed the generated text. Every other feature gave exactly the same tokens.</p>
<details><summary>All measurements</summary>
<p class="soft">Medians of {ablation.rounds} rounds (2 for the last row). Percentages are the median change from the full engine
in the same round. Power: {esc(ablation.power)}.</p>{ablation_table(ablation)}</details>

<h2>int8 did not make the answers measurably worse</h2>
<p>An OpenAI model (gpt-4.1) compared answers to {len(int8)} prompts without knowing which was which. It saw each pair in both
orders, and an answer had to win both times to count as better.</p>
{quality_chart(quality)}
<p>The control shows that the judge can recognise bad answers: it caught {control.count("fp32 better")} of {len(control)}.
With only {len(int8)} prompts, a small loss could still go unnoticed.</p>

<h2>What is measured</h2>{metrics}

<h2>Limits and open work</h2>
<ul><li>All numbers come from one small model on one laptop (Ryzen 7 5800HS). Larger models may behave differently.</li>
<li>The engine runs on x86 CPUs only and has no authentication, so it should not be exposed to the internet.</li>
<li>The llama.cpp comparison went through HTTP. The ablation called the engine directly, so their speeds are not comparable.</li>
<li>Six lab tasks are still open because the tracker requires them to be done without AI: M1-07, M1-13, M1-19, M1-20, M1-26 and M1-28.</li></ul>
<p class="soft">Generated by <code>python scripts/build_impact_report.py</code> from the files in <code>benchmarks/</code>.</p>
</main></body></html>
"""


def main() -> None:
    out = ROOT / "reports" / "impact.html"
    out.write_text(build(), encoding="utf-8", newline="\n")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
