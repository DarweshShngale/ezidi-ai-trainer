#!/usr/bin/env python3
"""QLoRA fine-tune Gemma-4-12B-it for Êzidî with Unsloth.

Runs on a free Colab T4 / Kaggle GPU (borderline for 12B: seq 1024,
batch 1, gradient checkpointing). Writes progress.json (step/loss/history)
for the Ezidi AI Trainer UI, saves LoRA adapter + checkpoints, and can
resume from the latest checkpoint.

Usage:
  python scripts/train_unsloth.py --dataset data/dataset.jsonl \
      --settings data/settings.json --progress data/progress.json
  python scripts/train_unsloth.py ... --resume latest
"""
import argparse, json, os
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset.jsonl")
    ap.add_argument("--settings", default="data/settings.json")
    ap.add_argument("--progress", default="data/progress.json")
    ap.add_argument("--resume", default=None, help="'latest' or checkpoint path")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    cfg = {
        "base_model": "unsloth/gemma-4-12B-it", "max_seq_length": 1024,
        "lora_r": 16, "lora_alpha": 16, "learning_rate": 2e-4,
        "epochs": 3, "batch_size": 1, "grad_accum": 8,
        "warmup_ratio": 0.03, "save_steps": 50,
        "output_dir": "data/checkpoints",
    }
    if Path(args.settings).exists():
        cfg.update(json.loads(Path(args.settings).read_text(encoding="utf-8")))
    out_dir = args.output_dir or cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)

    import torch
    assert torch.cuda.is_available(), "يلزم GPU (Colab/Kaggle) للتدريب"
    from unsloth import FastModel
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback

    # Original weights (not GGUF), 4-bit QLoRA. Unsloth's mirror of
    # google/gemma-4-12B-it; set base_model to the google/ id if preferred.
    model, tokenizer = FastModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True,
        full_finetuning=False,
    )
    model = FastModel.get_peft_model(
        model,
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=0,
        finetune_vision_layers=False, finetune_audio_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True, finetune_mlp_modules=True,
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    rows = [json.loads(l) for l in Path(args.dataset).read_text(encoding="utf-8").splitlines() if l.strip()]
    assert rows, "مجموعة البيانات فارغة"
    def to_text(r):
        user = r.get("instruction", "")
        if r.get("input"):
            user = f"{user}\n\n{r['input']}" if user else r["input"]
        msgs = []
        if user:
            msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": r.get("output", "")})
        return {"text": tokenizer.apply_chat_template(msgs, tokenize=False)}
    ds = Dataset.from_list([to_text(r) for r in rows])
    print(f"أمثلة التدريب: {len(ds)}")

    history = []
    class Progress(TrainerCallback):
        def on_log(self, targs, state, control, logs=None, **kw):
            if logs and "loss" in logs:
                history.append({"step": state.global_step, "loss": float(logs["loss"])})
                Path(args.progress).write_text(json.dumps({
                    "step": state.global_step,
                    "total_steps": state.max_steps,
                    "loss": float(logs["loss"]),
                    "epoch": state.epoch,
                    "history": history[-500:],
                }, ensure_ascii=False), encoding="utf-8")

    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=ds,
        args=SFTConfig(
            per_device_train_batch_size=cfg["batch_size"],
            gradient_accumulation_steps=cfg["grad_accum"],
            warmup_ratio=cfg["warmup_ratio"],
            num_train_epochs=cfg["epochs"],
            learning_rate=cfg["learning_rate"],
            logging_steps=1,
            save_steps=cfg["save_steps"],
            save_strategy="steps",
            output_dir=out_dir,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            report_to="none",
            dataset_text_field="text",
            max_length=cfg["max_seq_length"],
        ),
        callbacks=[Progress()],
    )

    resume = None
    if args.resume:
        if args.resume == "latest":
            ckpts = sorted(Path(out_dir).glob("checkpoint-*"),
                           key=lambda p: int(p.name.split("-")[-1]))
            resume = str(ckpts[-1]) if ckpts else None
        else:
            resume = args.resume
        print("استئناف من:", resume)
    trainer.train(resume_from_checkpoint=resume)

    adapter_dir = os.path.join(out_dir, "ezidi-lora-adapter")
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print("تم حفظ محول LoRA في:", adapter_dir)
    print("الخطوة التالية: python scripts/export_gguf.py --adapter", adapter_dir)

if __name__ == "__main__":
    main()
