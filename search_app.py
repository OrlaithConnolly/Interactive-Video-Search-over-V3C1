import argparse
import csv
import io
import os
import random
import zipfile

import numpy as np
import open_clip
import torch
from flask import Flask, abort, jsonify, request, send_file
from PIL import Image

from dres_client import DresClient
from text_search import TextIndex

DATA = "assignment2_data"
THUMBS = os.path.join(DATA, "thumbnails")
VIDEOS = os.path.join(DATA, "videos_480p")
TOP_K = 100

MODELS = {
    "b32": ("ViT-B-32", "laion2b_s34b_b79k", ""),
    "siglip": ("ViT-B-16-SigLIP", "webli", "_siglip"),
}
parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=MODELS, default="b32", help="b32 (original) or siglip")
args, _ = parser.parse_known_args()
MODEL, PRETRAINED, SUFFIX = MODELS[args.model]

print(f"Loading {MODEL} ...")
model, _, preprocess = open_clip.create_model_and_transforms(MODEL, pretrained=PRETRAINED)
model.eval()
tokenizer = open_clip.get_tokenizer(MODEL)

vectors = np.load(f"clip_vectors{SUFFIX}.npy")
with open(f"clip_shots{SUFFIX}.csv") as f:
    shot_keys = [(r["v3cId"], int(r["shot"])) for r in csv.DictReader(f)]
row_of = {key: i for i, key in enumerate(shot_keys)}

times = {}
with open("shots.csv") as f:
    for r in csv.DictReader(f):
        times[(r["v3cId"], int(r["shot"]))] = (int(r["start_ms"]), int(r["end_ms"]))
text_index = TextIndex(times)
dres = DresClient()
print("DRES:", "DRY RUN (no dres_config.json)" if dres.dry_run else dres.config["server"])
print(f"Ready: {len(shot_keys)} shots, model {MODEL}")


def normalise(v):
    v = np.asarray(v, dtype="float32").reshape(-1)
    # v̂ = v / ‖v‖
    return v / np.linalg.norm(v)


def text_vector(text):
    with torch.no_grad():
        v = model.encode_text(tokenizer([text]))
    return normalise(v.numpy())


def image_vector(file_bytes):
    image = preprocess(Image.open(io.BytesIO(file_bytes)).convert("RGB"))
    with torch.no_grad():
        v = model.encode_image(torch.stack([image]))
    return normalise(v.numpy())


def fuse(ranked_lists, k=TOP_K):
    total = {}
    for ranked in ranked_lists:
        for rank, (key, _) in enumerate(ranked):
            # reciprocal rank fusion: RRF(d) = Σ_lists 1 / (60 + rank(d))
            total[key] = total.get(key, 0) + 1 / (60 + rank)
    return sorted(total.items(), key=lambda x: -x[1])[:k]


def top_shots(query_vec, k=TOP_K):
    # cosine similarity: cos(q, d) = q · d  (both unit length)
    scores = vectors @ query_vec
    best = np.argsort(-scores)[:k]
    return [(shot_keys[i], float(scores[i])) for i in best]


app = Flask(__name__)

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Shot search</title>
<style>
 body{font-family:sans-serif;margin:16px;background:#fafafa}
 form{display:inline-block;margin-right:16px}
 .grid{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
 .cell{width:200px;font-size:12px;background:#fff;border:1px solid #ddd;padding:4px}
 .cell img{width:200px;cursor:pointer}
 #player{position:sticky;top:0;background:#fff;border:1px solid #ccc;padding:8px;display:none}
 video{max-width:640px;width:100%}
 code{background:#eee;padding:2px 4px}
</style></head><body>
<div style="margin-bottom:8px">DRES evaluation: <select id="evalsel"><option value="">(loading...)</option></select>
 <button onclick="loadEvals()">refresh</button></div>
<div id="player"><video id="vid" controls></video>
 <div>Answer: <code id="answer"></code> <button onclick="replay()">replay shot</button>
 <button onclick="submitAnswer()" style="background:#c33;color:#fff">SUBMIT to DRES</button>
 <span id="result"></span></div></div>
<form action="/" method="get"><input name="q" size="50" placeholder="describe the shot" value="{q}">
 <select name="mode">{modes}</select>
 <label><input type="checkbox" name="diverse" value="1" {diverse}> one per video (AVS)</label>
 <button>Text search</button></form>
<form id="imgform" action="/image" method="post" enctype="multipart/form-data"><input id="imgfile" type="file" name="img">
 <button>Image search</button> <small>or press Ctrl+V to paste a screenshot / drop an image here</small></form>
<div>{info}</div><div class="grid">{cells}</div>
<script>
function searchWithImage(files){
  if (!files || !files.length || !files[0].type.startsWith('image/')) return false;
  const dt = new DataTransfer(); dt.items.add(files[0]);
  document.getElementById('imgfile').files = dt.files;
  document.getElementById('imgform').submit();
  return true;
}
document.addEventListener('paste', e => {
  if (e.target.tagName === 'INPUT' && e.target.type === 'text' && !e.clipboardData.files.length) return;
  if (searchWithImage(e.clipboardData.files)) e.preventDefault();
});
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => { if (searchWithImage(e.dataTransfer.files)) e.preventDefault(); });
let endSec = 0;
function play(v, start, end){
  const vid = document.getElementById('vid');
  document.getElementById('player').style.display = 'block';
  if (!vid.src.endsWith('/video/' + v)) vid.src = '/video/' + v;
  endSec = end / 1000;
  vid.onloadedmetadata = () => { vid.currentTime = start / 1000; vid.play(); };
  if (vid.readyState > 0) { vid.currentTime = start / 1000; vid.play(); }
  vid.dataset.start = start / 1000;
  current = {v: v, start: start, end: end};
  document.getElementById('result').textContent = '';
  document.getElementById('answer').textContent = v + '  start=' + start + ' ms  end=' + end + ' ms';
}
let current = null;
async function quickSubmit(v, start, end){
  play(v, start, end);
  await submitAnswer();
}
async function submitAnswer(){
  if (!current) return;
  const sel = document.getElementById('evalsel');
  const evalName = sel.options[sel.selectedIndex] ? sel.options[sel.selectedIndex].text : '';
  if (!confirm('Submit ' + current.v + ' ' + current.start + '-' + current.end + ' ms to ' + evalName + '? Wrong answers cost points.')) return;
  const body = Object.assign({}, current, {evaluation: sel.value});
  const r = await fetch('/submit', {method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify(body)});
  document.getElementById('result').textContent = JSON.stringify(await r.json());
}
async function loadEvals(){
  const sel = document.getElementById('evalsel');
  let saved = '';
  try { saved = localStorage.getItem('evaluation') || ''; } catch (e) {}
  try {
    const list = await (await fetch('/evaluations')).json();
    sel.innerHTML = '';
    if (list.error) { sel.innerHTML = '<option value="">' + list.error + '</option>'; return; }
    if (!list.length) { sel.innerHTML = '<option value="">no ACTIVE evaluation</option>'; return; }
    for (const e of list) {
      const o = document.createElement('option');
      o.value = e.id; o.textContent = e.name + ' (' + e.id.slice(0, 8) + ')';
      if (e.id === saved) o.selected = true;
      sel.appendChild(o);
    }
  } catch (e) { sel.innerHTML = '<option value="">could not reach DRES</option>'; }
}
document.getElementById('evalsel').onchange = e => { try { localStorage.setItem('evaluation', e.target.value); } catch (err) {} };
loadEvals();
function replay(){ const vid = document.getElementById('vid'); vid.currentTime = vid.dataset.start; vid.play(); }
document.getElementById('vid').ontimeupdate = e => { if (e.target.currentTime > endSec + 2) e.target.pause(); };
</script></body></html>"""


MODES = [("both", "Both (visual + speech)"), ("visual", "Visual only (CLIP)"), ("speech", "Speech + title only")]


def one_per_video(results, k=TOP_K):
    seen, kept = set(), []
    for (v, s), score in results:
        if v not in seen:
            seen.add(v)
            kept.append(((v, s), score))
    return kept[:k]


def render(results, q="", info="", mode="both", diverse=False):
    cells = []
    for (v, s), score in results:
        start, end = times.get((v, s), (0, 0))
        said = text_index.speech.get((v, s), "")[:120].replace("<", "&lt;")
        cells.append(
            f'<div class="cell"><img loading="lazy" src="/thumb/{v}/{s}" '
            f'onclick="play(\'{v}\',{start},{end})">'
            f'<br>{v} shot {s} ({score:.3f})'
            f'<br><b>{start}–{end} ms</b> ({start / 1000:.1f}–{end / 1000:.1f} s)'
            f'<br><a href="/similar/{v}/{s}">more like this</a>'
            f' · <a href="/around/{v}/{s}">shots around this</a>'
            f' · <a href="#" onclick="quickSubmit(\'{v}\',{start},{end});return false">submit</a>'
            f'<br><i>{said}</i></div>')
    q = q.replace('"', "&quot;").replace("<", "&lt;")
    modes = "".join(f'<option value="{m}"{" selected" if m == mode else ""}>{label}</option>'
                    for m, label in MODES)
    return (PAGE.replace("{q}", q).replace("{modes}", modes)
            .replace("{diverse}", "checked" if diverse else "")
            .replace("{info}", info).replace("{cells}", "".join(cells)))


@app.route("/")
def home():
    q = request.args.get("q", "").strip()
    if not q:
        return render([], info="Type a description or upload an image.")
    mode = request.args.get("mode", "both")
    diverse = request.args.get("diverse") == "1"
    k = 3000 if diverse else TOP_K
    if mode == "visual":
        results = top_shots(text_vector(q), k=k)
    elif mode == "speech":
        results = text_index.search(q, k=k)
    else:
        results = fuse([top_shots(text_vector(q), k=max(k, 1000)), text_index.search(q, k=max(k, 1000))], k=k)
    results = one_per_video(results) if diverse else results[:TOP_K]
    return render(results, q=q, mode=mode, diverse=diverse, info=f"Top {len(results)} shots for: {q}")


@app.route("/image", methods=["POST"])
def image_search():
    f = request.files.get("img")
    if not f:
        return render([], info="No image uploaded.")
    return render(top_shots(image_vector(f.read())), info="Shots most similar to your image")


@app.route("/similar/<v>/<int:s>")
def similar(v, s):
    if (v, s) not in row_of:
        abort(404)
    return render(top_shots(vectors[row_of[(v, s)]]), info=f"Shots similar to {v} shot {s}")


@app.route("/around/<v>/<int:s>")
def around(v, s):
    nearby = [((v, n), 0.0) for n in range(max(1, s - 15), s + 16) if (v, n) in times]
    return render(nearby, info=f"Shots around {v} shot {s} (in time order)")


@app.route("/practice")
def practice():
    v, s = random.choice(shot_keys)
    start, end = times.get((v, s), (0, 0))
    a, b = max(0, start - 2000) / 1000, (end + 2000) / 1000
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Practice</title></head>
<body style="font-family:sans-serif;margin:16px">
<h3>Find this shot (KIS-V practice) <span id="t">0</span> s</h3>
<video id="v" src="/video/{v}" muted autoplay style="max-width:640px;width:100%"></video>
<p><button onclick="document.getElementById('a').style.display='block'">reveal answer</button>
 <a href="/practice">new task</a></p>
<p id="a" style="display:none">Answer: {v} shot {s} ({start}-{end} ms)
 · <a href="/around/{v}/{s}" target="_blank">see it</a></p>
<script>
const v = document.getElementById('v');
v.onloadedmetadata = () => {{ v.currentTime = {a}; }};
v.ontimeupdate = () => {{ if (v.currentTime > {b}) v.currentTime = {a}; }};
let t = 0; setInterval(() => document.getElementById('t').textContent = ++t, 1000);
</script></body></html>"""


@app.route("/evaluations")
def evaluations():
    if dres.dry_run:
        return jsonify([{"id": "dry-run", "name": "DRY RUN"}])
    try:
        if dres.session is None:
            dres.login()
        active = [e for e in dres.evaluations() if e.get("status") == "ACTIVE"]
        return jsonify([{"id": e["id"], "name": e.get("name", "")} for e in active])
    except Exception as e:
        return jsonify({"error": str(e)})


@app.route("/submit", methods=["POST"])
def submit():
    a = request.get_json()
    try:
        if a.get("evaluation") and a["evaluation"] != "dry-run":
            dres.evaluation_id = a["evaluation"]
        result = dres.submit(a["v"], a["start"], a["end"])
    except Exception as e:
        result = {"error": str(e)}
    print("SUBMIT", a, "->", result)
    return jsonify(result)


@app.route("/thumb/<v>/<int:s>")
def thumb(v, s):
    path = os.path.join(THUMBS, v + ".zip")
    if not os.path.exists(path):
        abort(404)
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            base = os.path.basename(name)
            if base.startswith(f"shot{v}_{s}.") or base.startswith(f"shot{v}_{s}_"):
                kind = "image/png" if base.lower().endswith(".png") else "image/jpeg"
                return send_file(io.BytesIO(z.read(name)), mimetype=kind)
    abort(404)


@app.route("/video/<v>")
def video(v):
    for ext in (".mp4", ".mov", ".m4v"):
        path = os.path.join(VIDEOS, v + ext)
        if os.path.exists(path):
            return send_file(os.path.abspath(path), conditional=True)
    abort(404)


if __name__ == "__main__":
    app.run(debug=False)
