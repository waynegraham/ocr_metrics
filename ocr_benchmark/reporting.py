import pandas as pd, plotly.express as px, os
from jinja2 import Environment, BaseLoader

TEMPLATE = """
<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>OCR Benchmark Report</title>
<style>
body { font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif; margin: 24px; }
h1, h2 { margin-top: 1.2em; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
th, td { padding: 8px 10px; border: 1px solid #ddd; }
code { background: #f6f8fa; padding: 2px 4px; border-radius: 4px; }
.container { max-width: 1200px; margin: auto; }
.chart { margin: 24px 0; }
</style>
</head>
<body>
<div class="container">
<h1>OCR Benchmark Report</h1>
<p>Generated on {{ generated_on }}</p>

<h2>Leaderboard (Per-Book, Normalized CER & WER)</h2>
{{ leaderboard_table | safe }}

<h2>Heatmaps (Per-Page Errors)</h2>
<div class="chart">{{ cer_heatmap | safe }}</div>
<div class="chart">{{ wer_heatmap | safe }}</div>

<h2>Speed & Memory (Per-Book)</h2>
{{ perf_table | safe }}
</div>
</body>
</html>
"""

def to_html_table(df: pd.DataFrame) -> str:
    return df.to_html(index=False, float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else x)

def emit_report(per_page_csv: str, per_book_csv: str, out_html: str):
    dfp = pd.read_csv(per_page_csv)
    dfb = pd.read_csv(per_book_csv)

    # Leaderboard by book: mean normalized CER/WER per engine
    leaderboard = dfb.sort_values(["book_id", "norm_cer", "norm_wer"])
    leaderboard_html = to_html_table(leaderboard)

    # Heatmaps for sample book(s)
    # Pivot per-page cer for a heatmap
    cer_pivot = dfp.pivot_table(index="page", columns="engine", values="norm_cer", aggfunc="mean")
    wer_pivot = dfp.pivot_table(index="page", columns="engine", values="norm_wer", aggfunc="mean")

    cer_fig = px.imshow(cer_pivot, aspect="auto", title="Normalized CER per page")
    wer_fig = px.imshow(wer_pivot, aspect="auto", title="Normalized WER per page")

    cer_html = cer_fig.to_html(include_plotlyjs="cdn", full_html=False)
    wer_html = wer_fig.to_html(include_plotlyjs=False, full_html=False)

    perf_cols = ["book_id","engine","avg_time_sec","avg_cpu_mem_mb","avg_gpu_mem_mb","pages"]
    perf = dfb[perf_cols]
    perf_html = to_html_table(perf)

    html = Environment(loader=BaseLoader).from_string(TEMPLATE).render(
        generated_on=str(pd.Timestamp.now()),
        leaderboard_table=leaderboard_html,
        cer_heatmap=cer_html,
        wer_heatmap=wer_html,
        perf_table=perf_html,
    )
    os.makedirs(os.path.dirname(out_html), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
