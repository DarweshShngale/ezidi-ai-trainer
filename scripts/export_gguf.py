#!/usr/bin/env python3
"""Merge LoRA into Gemma-4-12B-it and export GGUF quantizations.

Produces Ezidi-Gemma-4-12B-it-GGUF/ with Q2_K, Q3_K_M, Q4_K_M, Q5_K_M
(whichever llama.cpp supports), compatible with llama.cpp / PocketPal AI.

Needs: GPU or large RAM for merge, plus a llama.cpp checkout
(set LLAMA_CPP_DIR or pass --llama-cpp; cloned automatically if git exists).

Usage:
  python scripts/export_gguf.py --adapter data/checkpoints/ezidi-lora-adapter
"""
import argparse, os, shutil, subprocess, sys
from pathlib import Path

QUANTS = ["Q2_K", "Q3_K_M", "Q4_K_M", "Q5_K_M"]
NAME = "Ezidi-Gemma-4-12B-it"

def run(cmd, **kw):
    print("+", " ".join(map(str, cmd)))
    subprocess.run(cmd, check=True, **kw)

def cpu_merge(args, merged):
    """Merge LoRA shard-by-shard on CPU: never hold full model in RAM."""
    import json
    import torch
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    base_dir = Path(snapshot_download(args.base_model))
    adapter = Path(args.adapter)
    acfg = json.loads((adapter / "adapter_config.json").read_text())
    scale = acfg["lora_alpha"] / acfg["r"]
    aw = load_file(str(adapter / "adapter_model.safetensors"))
    # map base weight name -> (A, B)
    deltas = {}
    for k, v in aw.items():
        if ".lora_A." in k:
            base_key = k.split(".lora_A.")[0]
            b_key = k.replace(".lora_A.", ".lora_B.")
            if b_key in aw and not any(x in base_key for x in ("embed_vision","embed_audio","vision_tower","audio_tower")):
                deltas[base_key + ".weight"] = (v, aw[b_key])
    print(f"LoRA targets: {len(deltas)}")
    merged.mkdir(parents=True, exist_ok=True)
    index_path = base_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text())
        shards = sorted(set(index["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    applied = 0
    for shard in shards:
        out_tensors = {}
        with safe_open(str(base_dir / shard), framework="pt") as f:
            for key in f.keys():
                t = f.get_tensor(key)
                # adapter keys may carry base_model.model. prefix variants
                cand = [key, "base_model.model." + key, "base_model." + key]
                hit = next((c for c in cand if c in deltas), None)
                if hit:
                    A, B = deltas[hit]
                    delta = (B.float() @ A.float()) * scale
                    t = (t.float() + delta).to(t.dtype)
                    applied += 1
                out_tensors[key] = t.contiguous()
        save_file(out_tensors, str(merged / shard), metadata={"format": "pt"})
        print("merged shard", shard)
        del out_tensors
    print(f"applied {applied}/{len(deltas)} LoRA deltas")
    if applied == 0:
        raise RuntimeError("no LoRA deltas matched base keys; check prefixes")
    for name in os.listdir(base_dir):
        if name.endswith(".safetensors") or name in ("model.safetensors.index.json",):
            if name == "model.safetensors.index.json":
                shutil.copy2(base_dir / name, merged / name)
            continue
        src = base_dir / name
        if src.is_file():
            shutil.copy2(src, merged / name)
    cfg_path = merged / "config.json"
    mcfg = json.loads(cfg_path.read_text())
    mcfg.pop("quantization_config", None)
    cfg_path.write_text(json.dumps(mcfg, indent=2))
    from transformers import AutoTokenizer
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(str(merged))
    print("CPU merge done:", merged)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base-model", default="unsloth/gemma-4-12B-it")
    ap.add_argument("--out", default=f"{NAME}-GGUF")
    ap.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP_DIR", "llama.cpp"))
    ap.add_argument("--quants", default=",".join(QUANTS))
    ap.add_argument("--copy-to", default=None, help="copy each quantized GGUF here immediately (e.g. Drive folder)")
    ap.add_argument("--cpu-merge", action="store_true", help="shard-by-shard CPU merge (low RAM, no GPU)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    merged = out / "merged-hf"

    # 1) Merge LoRA into the original weights (16-bit).
    # NOTE: loading the adapter folder directly via FastModel fails on
    # Gemma-4 multimodal (KeyError embed_vision.embedding_projection),
    # so load the base model first, then attach the adapter with PEFT.
    if args.cpu_merge and not (merged / "config.json").exists():
        cpu_merge(args, merged)
    if not (merged / "config.json").exists():
        # Do NOT import unsloth here: its PEFT patching breaks on Gemma-4's
        # embed_vision module (KeyError embed_vision.embedding_projection).
        # Plain transformers + peft merges cleanly.
        import json, torch
        from transformers import AutoTokenizer, BitsAndBytesConfig
        # Sanitize a local copy of the adapter: Unsloth's target_modules
        # regex also matches embed_vision.embedding_projection, which PEFT
        # then fails to find (KeyError). Restrict to language projections
        # and drop any vision/audio keys from the adapter weights.
        import shutil as _sh
        clean = out / "adapter-clean"
        if clean.exists():
            _sh.rmtree(clean)
        _sh.copytree(args.adapter, clean)
        cfg = json.loads((clean / "adapter_config.json").read_text())
        cfg["target_modules"] = ["q_proj", "k_proj", "v_proj", "o_proj",
                                 "gate_proj", "up_proj", "down_proj"]
        cfg.pop("auto_mapping", None)
        (clean / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
        from safetensors.torch import load_file, save_file
        weights = load_file(str(clean / "adapter_model.safetensors"))
        bad = [k for k in weights if any(
            s in k for s in ("embed_vision", "embed_audio",
                             "vision_tower", "audio_tower"))]
        for k in bad:
            del weights[k]
        if bad:
            print(f"حُذفت {len(bad)} مفاتيح رؤية/صوت من الـ adapter")
            save_file(weights, str(clean / "adapter_model.safetensors"),
                      metadata={"format": "pt"})
        model = None
        last_err = None
        bnb = BitsAndBytesConfig(load_in_4bit=True,
                                 bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        for cls_name in ("Gemma4UnifiedForConditionalGeneration",
                         "AutoModelForImageTextToText",
                         "AutoModelForVision2Seq",
                         "AutoModelForCausalLM"):
            try:
                import transformers
                cls = getattr(transformers, cls_name)
                model = cls.from_pretrained(
                    args.base_model, quantization_config=bnb,
                    torch_dtype=torch.bfloat16, device_map="auto")
                print("حُمّل الأساس عبر:", cls_name)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"فشل {cls_name}: {e}")
        if model is None:
            raise RuntimeError(f"تعذّر تحميل النموذج الأساسي: {last_err}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(clean))
        model = model.merge_and_unload()
        # Base was loaded 4-bit; llama.cpp cannot convert bnb weights
        # (NotImplementedError: Quant method not yet supported).
        # Dequantize to BF16 before saving.
        if hasattr(model, "dequantize"):
            print("فكّ ضغط النموذج المدمج إلى BF16…")
            model = model.dequantize()
        model = model.to(torch.bfloat16)
        model.save_pretrained(str(merged), safe_serialization=True)
        cfg_path = merged / "config.json"
        mcfg = json.loads(cfg_path.read_text())
        mcfg.pop("quantization_config", None)
        cfg_path.write_text(json.dumps(mcfg, indent=2))
        AutoTokenizer.from_pretrained(args.adapter).save_pretrained(str(merged))
        print("تم الدمج في:", merged)

    # 2) llama.cpp: convert HF -> GGUF (bf16), then quantize.
    lc = Path(args.llama_cpp)
    if not (lc / "convert_hf_to_gguf.py").exists():
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggml-org/llama.cpp", str(lc)])
    quantize = lc / "build" / "bin" / "llama-quantize"
    if not quantize.exists():
        run(["cmake", "-B", str(lc / "build"), "-S", str(lc),
             "-DCMAKE_BUILD_TYPE=Release"])
        run(["cmake", "--build", str(lc / "build"), "--target",
             "llama-quantize", "-j", str(os.cpu_count() or 2)])

    bf16 = out / f"{NAME}-BF16.gguf"
    if not bf16.exists():
        run([sys.executable, str(lc / "convert_hf_to_gguf.py"), str(merged),
             "--outfile", str(bf16), "--outtype", "bf16"])

    for q in args.quants.split(","):
        q = q.strip()
        dest = out / f"{NAME}-{q}.gguf"
        try:
            if dest.exists() and dest.stat().st_size > 0:
                print("موجود مسبقاً:", dest)
            else:
                run([str(quantize), str(bf16), str(dest), q])
                print("تم:", dest, f"({dest.stat().st_size/1e9:.2f} GB)")
            if args.copy_to:
                dst = Path(args.copy_to); dst.mkdir(parents=True, exist_ok=True)
                copied = dst / dest.name
                # Copy even when the local file pre-existed: a previous run
                # may have died after quantizing but before copying.
                # If the destination (e.g. Drive) lacks space for this
                # quant, skip only this copy and keep going so smaller
                # quants later in the list still get copied.
                need = dest.stat().st_size
                if copied.exists() and copied.stat().st_size == need:
                    print("موجود في الوجهة بحجم صحيح:", copied)
                elif shutil.disk_usage(dst).free < need:
                    print(f"تحذير: مساحة الوجهة غير كافية لنسخ {q} "
                          f"({need/1e9:.2f} GB) — تُرك محلياً وتابَع التصدير")
                else:
                    try:
                        shutil.copy2(dest, copied)
                    except OSError as e:
                        print(f"تحذير: فشل نسخ {q} إلى الوجهة ({e}) — "
                              "تابَع التصدير لبقية النسخ")
                    else:
                        if copied.stat().st_size != need:
                            print(f"تحذير: حجم نسخة {q} لا يطابق الأصل")
                        else:
                            print("نُسخ وتُحقق من الحجم:", copied,
                                  f"({copied.stat().st_size/1e9:.2f} GB)")
        except subprocess.CalledProcessError:
            print(f"تحذير: التكميم {q} غير مدعوم في نسخة llama.cpp هذه — تم تخطيه")

    print("\nللاختبار مع llama.cpp:")
    print(f"  llama-cli -m {out}/{NAME}-Q4_K_M.gguf -p 'Silav' -n 128")
    print("للهاتف: انسخ ملف Q4_K_M (أو Q3_K_M للأجهزة الأضعف) إلى PocketPal AI واستورده كنموذج محلي.")

if __name__ == "__main__":
    main()
