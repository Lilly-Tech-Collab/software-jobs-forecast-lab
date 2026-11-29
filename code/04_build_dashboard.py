"""
Final Project - Step 4: build the interactive dashboard (Option B)
Injects output/dashboard_data.json (written by 03_models_and_evaluation.R) into
code/dashboard_template.html and writes dashboard/index.html - a single self-contained page
(Plotly.js 2.35.2 inlined from code/vendor, so it also works offline) that can be opened locally or published with GitHub Pages.

The whole pipeline can be refreshed with new Indeed data by running, in order:
  Rscript code/01_data_prep.R ; python code/02_ai_forecasts.py ; Rscript code/03_models_and_evaluation.R ;
  python code/04_build_dashboard.py
AI acknowledgment: written with help from Claude Code (Anthropic).
"""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "output" / "dashboard_data.json").read_text(encoding="utf-8"))
tpl = (ROOT / "code" / "dashboard_template.html").read_text(encoding="utf-8")
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
out = ROOT / "dashboard"; out.mkdir(exist_ok=True)
plotly = (ROOT / "code" / "vendor" / "plotly-2.35.2.min.js").read_text(encoding="utf-8")   # MIT licence; inlined so the page works offline
html = tpl.replace("__DATA__", payload)
html = html.replace("<script>__PLOTLY__</script>", "<script>" + plotly.replace("</script", "<\\/script") + "</script>")
(out / "index.html").write_text(html, encoding="utf-8")
print("dashboard/index.html written,", round((out / "index.html").stat().st_size / 1e6, 2), "MB")
