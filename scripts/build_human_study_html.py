"""Generate a standalone blind A/B human preference study HTML page.

Compares L_RST_Full400_Ep94 + Adaptive ISP Finish (T+M) against official
Retinexformer_LOLv1 across 16 diverse scenes (4 LIME, 4 DICM, 4 MEF, 4 VV)
with randomized Left/Right placement (seeded) and zero labels leaked to raters.
"""

from __future__ import annotations

import base64
import glob
import io
import json
import os
import random
import sys

if os.name == "nt":
    os.environ.setdefault("TORCH_HOME", r"D:\torch_cache")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
from PIL import Image

from isp_finish import adaptive_isp_finish
from scripts.eval_official_sota import load_retinexformer
from scripts.eval_unpaired import load_img_tensor
from scripts.evaluate_unified import load_model_from_spec


def to_data_uri(arr: np.ndarray, max_w: int = 560) -> str:
    im = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if im.width > max_w:
        nh = int(im.height * (max_w / im.width))
        im = im.resize((max_w, nh), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=86, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def run_model(model, x: torch.Tensor, device: torch.device) -> np.ndarray:
    xd = x.to(device)
    _, _, h0, w0 = xd.shape
    ph, pw = (8 - h0 % 8) % 8, (8 - w0 % 8) % 8
    xi = torch.nn.functional.pad(xd, (0, pw, 0, ph), mode="reflect") if (ph or pw) else xd
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        p = model(xi)[:, :, :h0, :w0].float().clamp(0, 1)
    out = p.squeeze(0).cpu().numpy().transpose(1, 2, 0)
    del xd, xi, p
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lrst = load_model_from_spec(
        "L_RST",
        os.path.join(ROOT, "experiments/kaggle_outputs_lrst_full400/outputs/checkpoints/latest_checkpoint.pth"),
        device,
        use_ema=True,
    )
    rf = load_retinexformer("LOL_v1.pth", device)

    rng = random.Random(2026)
    sets = [
        ("LIME", "data/benchmarks/LIME", 4),
        ("DICM", "data/benchmarks/DICM_69", 4),
        ("MEF", "data/benchmarks/MEF", 4),
        ("VV", "data/benchmarks/VV", 4),
    ]
    items = []
    answer_key = []
    for ds, rel, k in sets:
        files = sorted(
            p for p in glob.glob(os.path.join(ROOT, rel, "*.*"))
            if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif"))
        )
        chosen = rng.sample(files, min(k, len(files)))
        for fp in chosen:
            x = load_img_tensor(fp, max_side=640)
            inp = x.squeeze(0).numpy().transpose(1, 2, 0)
            p_lrst = run_model(lrst, x, device)
            p_isp = adaptive_isp_finish(
                p_lrst, inp, use_exp_gate=True, use_tone_map=True, use_mertens=True,
                use_denoise_detail=False, use_chroma_denoise=False,
            )
            p_rf = run_model(rf, x, device)
            flip = rng.random() < 0.5
            left, right = (p_rf, p_isp) if flip else (p_isp, p_rf)
            left_src = "Retinexformer" if flip else "L_RST_ISP"
            idx = len(items)
            items.append({
                "id": idx,
                "dataset": ds,
                "file": os.path.basename(fp),
                "inp": to_data_uri(inp),
                "left": to_data_uri(left),
                "right": to_data_uri(right),
            })
            answer_key.append({"id": idx, "dataset": ds, "file": os.path.basename(fp), "left": left_src, "right": "L_RST_ISP" if flip else "Retinexformer"})

    del lrst, rf
    if device.type == "cuda":
        torch.cuda.empty_cache()

    os.makedirs(os.path.join(ROOT, "Results"), exist_ok=True)
    with open(os.path.join(ROOT, "Results/human_study_key.json"), "w", encoding="utf-8") as f:
        json.dump(answer_key, f, indent=2)

    data_js = json.dumps(items)
    key_js = json.dumps(answer_key)
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Blind Low-Light Image Quality Study (16 Scenes)</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  p.sub {{ color: #94a3b8; margin: 0 0 18px; font-size: 14px; }}
  .card {{ background: #1e293b; border-radius: 12px; padding: 18px; border: 1px solid #334155; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 12px; align-items: start; }}
  .panel img {{ width: 100%; border-radius: 8px; display: block; background: #020617; }}
  .panel span {{ display: block; font-size: 13px; color: #cbd5e1; margin-bottom: 6px; font-weight: 600; }}
  .btns {{ display: flex; gap: 12px; margin-top: 16px; justify-content: center; flex-wrap: wrap; }}
  button {{ padding: 12px 24px; border: 0; border-radius: 8px; font-size: 15px; font-weight: 600; cursor: pointer; }}
  .b-opt {{ background: #2563eb; color: #fff; }}
  .b-opt:hover {{ background: #1d4ed8; }}
  .b-tie {{ background: #475569; color: #fff; }}
  .b-dl {{ background: #16a34a; color: #fff; }}
  .prog {{ font-size: 14px; color: #38bdf8; margin-bottom: 10px; }}
  #summary {{ display: none; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Blind Low-Light Image Enhancement Preference Study</h1>
  <p class="sub">Pick which enhanced image (<b>A</b> or <b>B</b>) looks cleaner, sharper, and more naturally exposed relative to the Dark Input. Left/Right order is randomized.</p>
  <div class="card" id="quiz">
    <div class="prog" id="prog"></div>
    <div class="grid">
      <div class="panel"><span>Dark Input</span><img id="imgIn"></div>
      <div class="panel"><span>Candidate A</span><img id="imgL"></div>
      <div class="panel"><span>Candidate B</span><img id="imgR"></div>
    </div>
    <div class="btns">
      <button class="b-tie" id="btnBack" onclick="goBack()">← Back</button>
      <button class="b-opt" onclick="vote('left')">Prefer A</button>
      <button class="b-tie" onclick="vote('tie')">Tie / Equal</button>
      <button class="b-opt" onclick="vote('right')">Prefer B</button>
    </div>
    <p class="sub" style="margin:12px 0 0;text-align:center;font-size:12px;">Progress auto-saves in your browser. <a href="#" style="color:#94a3b8" onclick="resetStudy();return false;">Reset</a></p>
  </div>
  <div class="card" id="summary">
    <h2>Done! Thank you for rating all 16 scenes.</h2>
    <p id="resText"></p>
    <div class="btns">
      <button class="b-dl" onclick="downloadRes()">Download Vote JSON</button>
      <button class="b-tie" onclick="resetStudy()">Start Over</button>
    </div>
  </div>
</div>
<script>
const ITEMS = {data_js};
const KEY = {key_js};
const STORE_KEY = 'llie_blind_study_v2_' + ITEMS.length;
let idx = 0;
let votes = [];
try {{
  const saved = JSON.parse(localStorage.getItem(STORE_KEY) || 'null');
  if (saved && Array.isArray(saved.votes) && Number.isInteger(saved.idx)) {{
    votes = saved.votes.slice(0, ITEMS.length);
    idx = Math.min(Math.max(0, saved.idx), ITEMS.length);
  }}
}} catch (_) {{}}
function persist() {{
  try {{ localStorage.setItem(STORE_KEY, JSON.stringify({{idx, votes}})); }} catch (_) {{}}
}}
function show() {{
  if (idx >= ITEMS.length) {{ finish(); return; }}
  document.getElementById('quiz').style.display = 'block';
  document.getElementById('summary').style.display = 'none';
  const it = ITEMS[idx];
  document.getElementById('prog').textContent = `Scene ${{idx+1}} / ${{ITEMS.length}} · Auto-saved (${{votes.length}}/${{ITEMS.length}})`;
  document.getElementById('imgIn').src = it.inp;
  document.getElementById('imgL').src = it.left;
  document.getElementById('imgR').src = it.right;
  document.getElementById('btnBack').disabled = (idx === 0);
}}
function vote(choice) {{
  if (idx >= ITEMS.length) return;
  const k = KEY[idx];
  const winner = choice === 'tie' ? 'Tie' : k[choice];
  votes[idx] = {{id: idx, dataset: k.dataset, file: k.file, choice, winner}};
  idx++;
  persist();
  show();
}}
function goBack() {{
  if (idx > 0) {{ idx--; persist(); show(); }}
}}
function resetStudy() {{
  if (!confirm('Clear all saved votes and restart from Scene 1?')) return;
  idx = 0; votes = [];
  try {{ localStorage.removeItem(STORE_KEY); }} catch (_) {{}}
  show();
}}
function finish() {{
  document.getElementById('quiz').style.display = 'none';
  document.getElementById('summary').style.display = 'block';
  const c = {{L_RST_ISP: 0, Retinexformer: 0, Tie: 0}};
  votes.forEach(v => {{ if (v && v.winner in c) c[v.winner]++; }});
  document.getElementById('resText').textContent = `L_RST + ISP: ${{c.L_RST_ISP}}/16 | Retinexformer: ${{c.Retinexformer}}/16 | Tie: ${{c.Tie}}/16`;
}}
function downloadRes() {{
  const blob = new Blob([JSON.stringify({{ts: new Date().toISOString(), votes}}, null, 2)], {{type: 'application/json'}});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'llie_blind_votes.json';
  a.click();
}}
show();
</script>
</body>
</html>
"""
    out_html = os.path.join(ROOT, "Results/blind_human_study.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Saved {out_html} ({os.path.getsize(out_html)/1024:.1f} KB) and Results/human_study_key.json")


if __name__ == "__main__":
    main()

