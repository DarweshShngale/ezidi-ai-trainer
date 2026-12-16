#!/usr/bin/env python3
"""Ezidi AI Trainer backend — stdlib only.

Serves the Arabic mobile web UI and a JSON API for:
- training-data CRUD + import (CSV/JSON/JSONL/TXT) + clean/dedupe
- training settings, start/stop/resume (launches scripts/train_unsloth.py
  when a GPU machine runs this server; on CPU-only hosts it reports that
  training must run in the Colab/Kaggle notebook)
- progress/loss from data/progress.json written by the training script
- checkpoints listing
- chat test proxy to a configured inference endpoint (EZIDI_CHAT_URL)

Data lives in data/dataset.jsonl (persistent). No secrets in code:
optional EZIDI_TRAINER_TOKEN env var protects write endpoints.
"""
import csv, io, json, os, re, signal, subprocess, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import urllib.request

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
DATASET = DATA / "dataset.jsonl"
SETTINGS = DATA / "settings.json"
PROGRESS = DATA / "progress.json"
CKPT_DIR = DATA / "checkpoints"
TOKEN = os.environ.get("EZIDI_TRAINER_TOKEN", "")
CHAT_URL = os.environ.get("EZIDI_CHAT_URL", "")  # e.g. http://127.0.0.1:8080/v1/chat/completions

DEFAULT_SETTINGS = {
    "base_model": "unsloth/gemma-4-12B-it",
    "max_seq_length": 1024, "lora_r": 16, "lora_alpha": 16,
    "learning_rate": 0.0002, "epochs": 3, "batch_size": 1,
    "grad_accum": 8, "warmup_ratio": 0.03, "save_steps": 50,
    "output_dir": "data/checkpoints",
}

def load_dataset():
    rows = []
    if DATASET.exists():
        for line in DATASET.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try: rows.append(json.loads(line))
                except json.JSONDecodeError: pass
    return rows

def save_dataset(rows):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = DATASET.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else ""), encoding="utf-8")
    tmp.replace(DATASET)

def load_settings():
    s = dict(DEFAULT_SETTINGS)
    if SETTINGS.exists():
        try: s.update(json.loads(SETTINGS.read_text(encoding="utf-8")))
        except json.JSONDecodeError: pass
    return s

def norm_row(r):
    """Accept many shapes -> {id, instruction, input, output, script, lang}"""
    if isinstance(r, str):
        return {"id": uuid.uuid4().hex[:12], "instruction": "", "input": "", "output": r.strip(), "script": "", "lang": ""}
    instr = r.get("instruction") or r.get("question") or r.get("prompt") or r.get("user") or ""
    out = r.get("output") or r.get("answer") or r.get("response") or r.get("assistant") or r.get("completion") or ""
    if not instr and not out and r.get("text"):
        out = r["text"]
    if r.get("conversations") or r.get("messages"):
        msgs = r.get("conversations") or r.get("messages")
        for m in msgs:
            role = m.get("role") or m.get("from") or ""
            content = m.get("content") or m.get("value") or ""
            if role in ("user", "human") and not instr: instr = content
            if role in ("assistant", "gpt") and not out: out = content
    return {
        "id": r.get("id") or uuid.uuid4().hex[:12],
        "instruction": str(instr).strip(), "input": str(r.get("input") or "").strip(),
        "output": str(out).strip(),
        "script": str(r.get("script") or ""), "lang": str(r.get("lang") or ""),
    }

def parse_import(fmt, content):
    rows = []
    if fmt == "jsonl":
        for line in content.splitlines():
            if line.strip(): rows.append(norm_row(json.loads(line)))
    elif fmt == "json":
        data = json.loads(content)
        if isinstance(data, dict): data = data.get("data") or [data]
        rows = [norm_row(r) for r in data]
    elif fmt == "csv":
        reader = csv.DictReader(io.StringIO(content))
        rows = [norm_row(r) for r in reader]
    elif fmt == "txt":
        # blocks separated by blank lines; "Q: ... A: ..." or plain text
        for block in re.split(r"\n\s*\n", content):
            block = block.strip()
            if not block: continue
            m = re.match(r"(?:Q|سؤال)[:：]\s*(.+?)\n(?:A|جواب|إجابة)[:：]\s*(.+)", block, re.S)
            if m: rows.append(norm_row({"instruction": m.group(1), "output": m.group(2)}))
            else: rows.append(norm_row(block))
    else:
        raise ValueError(f"صيغة غير مدعومة: {fmt}")
    return [r for r in rows if r["instruction"] or r["output"]]

def clean_rows(rows):
    seen, out, removed = set(), [], 0
    for r in rows:
        r = dict(r)
        for k in ("instruction", "input", "output"):
            r[k] = re.sub(r"[ \t]+", " ", (r.get(k) or "")).strip()
        if not r["instruction"] and not r["output"]:
            removed += 1; continue
        key = (r["instruction"].lower(), r["input"].lower(), r["output"].lower())
        if key in seen:
            removed += 1; continue
        seen.add(key); out.append(r)
    return out, removed

train_proc = None

def gpu_available():
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True, timeout=10).returncode == 0
    except Exception:
        return False

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send_json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def authed(self):
        return not TOKEN or self.headers.get("X-Trainer-Token") == TOKEN

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            f = ROOT / "web" / "index.html"
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        if path == "/api/health":
            return self.send_json({"ok": True, "gpu": gpu_available(),
                                   "rows": len(load_dataset()),
                                   "chat_configured": bool(CHAT_URL)})
        if path == "/api/data":
            return self.send_json({"rows": load_dataset()})
        if path == "/api/settings":
            return self.send_json(load_settings())
        if path == "/api/progress":
            p = {}
            if PROGRESS.exists():
                try: p = json.loads(PROGRESS.read_text(encoding="utf-8"))
                except json.JSONDecodeError: pass
            p["running"] = bool(train_proc and train_proc.poll() is None)
            p["gpu"] = gpu_available()
            return self.send_json(p)
        if path == "/api/checkpoints":
            items = []
            if CKPT_DIR.exists():
                for d in sorted(CKPT_DIR.iterdir()):
                    if d.is_dir():
                        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                        items.append({"name": d.name, "size_mb": round(size / 1e6, 1),
                                      "mtime": int(d.stat().st_mtime)})
            return self.send_json({"checkpoints": items})
        if path == "/api/export":
            rows = load_dataset()
            body = ("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n").encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Content-Disposition", "attachment; filename=ezidi-dataset.jsonl")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers(); self.wfile.write(body); return
        return self.send_json({"error": "غير موجود"}, 404)

    def do_POST(self):
        global train_proc
        path = urlparse(self.path).path
        if not self.authed():
            return self.send_json({"error": "رمز الوصول غير صحيح"}, 401)
        try:
            body = self.read_json()
        except Exception as e:
            return self.send_json({"error": f"JSON غير صالح: {e}"}, 400)

        if path == "/api/data":
            rows = load_dataset()
            row = norm_row(body); rows.append(row); save_dataset(rows)
            return self.send_json({"ok": True, "row": row, "total": len(rows)})
        if path == "/api/data/update":
            rows = load_dataset()
            for i, r in enumerate(rows):
                if r["id"] == body.get("id"):
                    rows[i] = norm_row({**r, **body}); save_dataset(rows)
                    return self.send_json({"ok": True, "row": rows[i]})
            return self.send_json({"error": "السجل غير موجود"}, 404)
        if path == "/api/data/delete":
            rows = [r for r in load_dataset() if r["id"] != body.get("id")]
            save_dataset(rows)
            return self.send_json({"ok": True, "total": len(rows)})
        if path == "/api/import":
            try:
                new = parse_import(body.get("format", ""), body.get("content", ""))
            except Exception as e:
                return self.send_json({"error": f"فشل الاستيراد: {e}"}, 400)
            rows = load_dataset() + new
            if body.get("dedupe", True):
                rows, removed = clean_rows(rows)
            else:
                removed = 0
            save_dataset(rows)
            return self.send_json({"ok": True, "imported": len(new), "removed_duplicates": removed, "total": len(rows)})
        if path == "/api/clean":
            rows, removed = clean_rows(load_dataset())
            save_dataset(rows)
            return self.send_json({"ok": True, "removed": removed, "total": len(rows)})
        if path == "/api/settings":
            s = load_settings(); s.update({k: v for k, v in body.items() if k in DEFAULT_SETTINGS})
            DATA.mkdir(parents=True, exist_ok=True)
            SETTINGS.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
            return self.send_json({"ok": True, "settings": s})
        if path in ("/api/train/start", "/api/train/resume"):
            if train_proc and train_proc.poll() is None:
                return self.send_json({"error": "التدريب يعمل بالفعل"}, 409)
            if not gpu_available():
                return self.send_json({
                    "error": "لا توجد GPU على هذا الخادم. شغّل التدريب من دفتر Colab/Kaggle المرفق بالمشروع، وستظهر نقاط الاستعادة والتقدم هنا بعد رفعها.",
                    "notebook": "notebooks/Ezidi_AI_Trainer_Colab.ipynb"}, 400)
            cmd = [sys.executable, str(ROOT / "scripts" / "train_unsloth.py"),
                   "--dataset", str(DATASET), "--settings", str(SETTINGS),
                   "--progress", str(PROGRESS)]
            if path.endswith("resume"):
                cmd += ["--resume", body.get("checkpoint", "latest")]
            log = open(DATA / "train.log", "ab")
            train_proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                          start_new_session=True, cwd=str(ROOT))
            return self.send_json({"ok": True, "pid": train_proc.pid})
        if path == "/api/train/stop":
            if train_proc and train_proc.poll() is None:
                os.killpg(os.getpgid(train_proc.pid), signal.SIGTERM)
                return self.send_json({"ok": True, "stopped": True})
            return self.send_json({"ok": True, "stopped": False})
        if path == "/api/chat":
            if not CHAT_URL:
                return self.send_json({"error": "لم يُربط خادم استدلال بعد. بعد التدريب والتصدير، شغّل llama-server محلياً أو ضع EZIDI_CHAT_URL لخادم متوافق مع OpenAI."}, 400)
            payload = json.dumps({
                "model": body.get("model", "Ezidi-Gemma-4-12B-it"),
                "messages": body.get("messages", []),
                "temperature": body.get("temperature", 0.7),
            }).encode("utf-8")
            req = urllib.request.Request(CHAT_URL, data=payload,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    return self.send_json(json.loads(r.read().decode("utf-8")))
            except Exception as e:
                return self.send_json({"error": f"فشل الاتصال بخادم النموذج: {e}"}, 502)
        return self.send_json({"error": "غير موجود"}, 404)

if __name__ == "__main__":
    DATA.mkdir(parents=True, exist_ok=True)
    port = int(os.environ.get("PORT", "7862"))
    print(f"Ezidi AI Trainer on http://0.0.0.0:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()
