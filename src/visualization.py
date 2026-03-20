from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
from plotly.utils import PlotlyJSONEncoder


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Mobile app sub-niche clusters</title>
  <style>
    :root {{
      color-scheme: light;
      --bg: #f8fafc;
      --panel: #ffffff;
      --text: #0f172a;
      --muted: #475569;
      --border: #dbe3ef;
      --shadow: 0 14px 32px rgba(15, 23, 42, 0.08);
    }}

    * {{
      box-sizing: border-box;
    }}

    body {{
      margin: 0;
      font-family: "Segoe UI", Arial, sans-serif;
      background: linear-gradient(180deg, #eef4ff 0%, var(--bg) 100%);
      color: var(--text);
    }}

    main {{
      max-width: 1440px;
      margin: 0 auto;
      padding: 32px 24px 40px;
    }}

    .header {{
      margin-bottom: 20px;
    }}

    .title {{
      margin: 0 0 10px;
      font-size: 30px;
      font-weight: 700;
      letter-spacing: -0.03em;
    }}

    .subtitle {{
      margin: 0;
      max-width: 900px;
      font-size: 15px;
      line-height: 1.6;
      color: var(--muted);
    }}

    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 20px;
      box-shadow: var(--shadow);
      overflow: hidden;
    }}

    .chart-shell {{
      min-height: 780px;
    }}

    #cluster-chart {{
      width: 100%;
      min-height: 780px;
    }}
  </style>
</head>
<body>
  <main>
    <section class="header">
      <h1 class="title">Mobile app sub-niche clusters</h1>
      <p class="subtitle">
        2D UMAP projection of app embeddings colored by detected sub-niche. Use the Plotly toolbar
        to zoom, pan, inspect clusters, and export a static image if needed.
      </p>
    </section>
    <section class="panel chart-shell">
      <div id="cluster-chart"></div>
    </section>
  </main>

  <script src="https://cdn.plot.ly/plotly-3.4.0.min.js" charset="utf-8"></script>
  <script>
    const figure = {figure_json};
    const config = {config_json};
    Plotly.newPlot("cluster-chart", figure.data, figure.layout, config);
  </script>
</body>
</html>
"""


def save_cluster_figure(frame: pd.DataFrame, output_path: str | Path) -> None:
    if frame.empty or "x" not in frame.columns or "y" not in frame.columns:
        return

    figure = px.scatter(
        frame,
        x="x",
        y="y",
        color="sub_niche_name",
        hover_data=["trackName", "cluster_id"],
        title="Mobile app sub-niche clusters",
    )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure_json = json.dumps(figure.to_plotly_json(), cls=PlotlyJSONEncoder, ensure_ascii=False, indent=2)
    config_json = json.dumps({"responsive": True, "displaylogo": False}, ensure_ascii=False, indent=2)
    path.write_text(
        HTML_TEMPLATE.format(figure_json=figure_json, config_json=config_json),
        encoding="utf-8",
    )
