# SPDX-License-Identifier: Apache-2.0
"""Worker for the PyTorch engine, run as `python -m tune_verdict.torch_worker JOB.json`.

Needs torch, transformers, peft, trl and datasets. Trains with TRL's SFTTrainer (LoRA or DoRA
through PEFT, or full fine-tuning), then writes one output per eval item."""
import json
import platform
import re
import sys
import tempfile
from importlib import metadata
from pathlib import Path

from tune_verdict.report import Reporter

# The optimizers of the MLX engine as PyTorch ones: (transformers optim name, weight decay).
# MLX's Adam has no weight decay; its AdamW defaults to 0.01.
OPTIMIZERS = {"adam": ("adamw_torch", 0.0), "adamw": ("adamw_torch", 0.01),
              "sgd": ("sgd", 0.0), "adafactor": ("adafactor", 0.0)}
VERSIONS = ("torch", "transformers", "peft", "trl", "datasets")


def settings(knobs, layer_count, linears):
    """The SFTConfig and LoraConfig keywords for these knobs; no PyTorch needed.

    LoRA goes on every linear layer of the decoder blocks; when only the last --layers blocks
    train, PEFT needs those layers by name (it refuses layers_to_transform with "all-linear")."""
    optim, decay = OPTIMIZERS[knobs["optimizer"]]
    sft = {"max_steps": knobs["iters"], "per_device_train_batch_size": knobs["batch_size"],
           "per_device_eval_batch_size": knobs["batch_size"],
           "learning_rate": knobs["learning_rate"],
           "lr_scheduler_type": ("constant_with_warmup"
                                 if knobs["lr_schedule"] == "constant" and knobs["warmup"]
                                 else knobs["lr_schedule"]),
           "warmup_steps": knobs["warmup"],
           "gradient_accumulation_steps": knobs["grad_accumulation"],
           "optim": optim, "weight_decay": decay,
           "logging_steps": knobs["steps_per_report"], "eval_strategy": "steps",
           "eval_steps": knobs["steps_per_eval"], "save_strategy": "no", "report_to": "none",
           "seed": knobs["seed"], "data_seed": knobs["seed"],
           "max_length": knobs["max_seq_length"], "completion_only_loss": knobs["mask_prompt"],
           "activation_checkpointing": knobs["grad_checkpoint"], "disable_tqdm": True}
    if knobs["fine_tune_type"] == "full":
        return sft, None
    lora = {"r": knobs["rank"], "lora_alpha": knobs["lora_alpha"],
            "lora_dropout": knobs["dropout"], "target_modules": "all-linear",
            "use_dora": knobs["fine_tune_type"] == "dora", "task_type": "CAUSAL_LM"}
    if 0 < knobs["layers"] < layer_count:
        lora["target_modules"] = sorted(linears)
        lora["layers_to_transform"] = list(range(layer_count - knobs["layers"], layer_count))
    return sft, lora


def trains(name, layers, layer_count):
    """Full fine-tuning: whether parameter NAME trains. As with mlx-lm, the last LAYERS decoder
    blocks train (all of them for -1, 0 or more than there are); embeddings and the head do not."""
    found = re.search(r"\.layers\.(\d+)\.", name)
    return bool(found) and (layers <= 0 or int(found.group(1)) >= layer_count - layers)


def linear_names(model, linear):
    """The names of the linear layers inside the decoder blocks, such as q_proj."""
    return {name.rsplit(".", 1)[-1] for name, module in model.named_modules()
            if isinstance(module, linear) and ".layers." in name}


def example(row):
    """An mlx-lm data row as a TRL one: a chat that ends with the answer becomes prompt and
    completion, so --mask-prompt can train on the answer only."""
    if "messages" in row:
        messages = row["messages"]
        if len(messages) > 1 and messages[-1].get("role") == "assistant":
            return {"prompt": messages[:-1], "completion": messages[-1:]}
        return {"messages": messages}
    if "prompt" in row and "completion" in row:
        return {"prompt": row["prompt"], "completion": row["completion"]}
    return {"text": row["text"]}


def _rows(path):
    with open(path, encoding="utf-8") as handle:
        return [example(json.loads(line)) for line in handle if line.strip()]


def _device(torch):
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def train(job, model, tokenizer, device, dtype, report):
    """Train in place; True when the alarm stopped the run."""
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer

    knobs = job["knobs"]
    report.start_training(job["tensorboard"], job["stop_above"])
    set_seed(knobs["seed"])  # before PEFT gives the adapter its starting weights
    text_config = model.config.get_text_config()
    layer_count = text_config.num_hidden_layers
    sft, lora = settings(knobs, layer_count, linear_names(model, torch.nn.Linear))
    if lora is None:
        for name, parameter in model.named_parameters():
            parameter.requires_grad = trains(name, knobs["layers"], layer_count)
    stopped = []

    class Report(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if stopped:  # nothing after the stop, as with MLX
                return
            logs, reason = logs or {}, None
            if "loss" in logs:
                reason = report.train({"iteration": state.global_step,
                                       "train_loss": float(logs["loss"]),
                                       "learning_rate": float(logs.get("learning_rate", 0.0))})
            if "eval_loss" in logs:
                reason = report.val({"iteration": state.global_step,
                                     "val_loss": float(logs["eval_loss"])}) or reason
            if reason:
                stopped.append(reason)
                control.should_training_stop = True
                control.should_evaluate = False

    data = Path(job["data"])
    with tempfile.TemporaryDirectory(prefix="tune-verdict-trainer-") as scratch:
        config = SFTConfig(output_dir=scratch, use_cpu=device == "cpu",
                           bf16=dtype is torch.bfloat16, **sft)
        trainer = SFTTrainer(model=model, args=config, processing_class=tokenizer,
                             train_dataset=Dataset.from_list(_rows(data / "train.jsonl")),
                             eval_dataset=Dataset.from_list(_rows(data / "valid.jsonl")),
                             peft_config=LoraConfig(**lora) if lora else None,
                             callbacks=[Report()])
        trainer.evaluate()  # the starting validation loss, for the alarm
        if not stopped:
            trainer.train()
        evaluated = [e["step"] for e in trainer.state.log_history if "eval_loss" in e]
        if not stopped and evaluated[-1] != trainer.state.global_step:
            trainer.evaluate()
        if stopped:
            return trainer.model, True
        trainable = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        report.emit({"event": "trainable", "parameters": int(trainable)})
        trainer.save_model(job["adapter_path"])
        return trainer.model, False


def score(job, model, tokenizer, device):
    import torch

    model.to(device)
    model.eval()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with open(job["outputs"], "w", encoding="utf-8") as out, torch.no_grad():
        for item in job["eval"]:
            if "messages" in item:
                inputs = tokenizer.apply_chat_template(item["messages"], add_generation_prompt=True,
                                                       return_tensors="pt", return_dict=True)
            else:
                inputs = tokenizer(item["prompt"], return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            tokens = model.generate(**inputs, max_new_tokens=job["max_tokens"], do_sample=False,
                                    pad_token_id=pad)
            text = tokenizer.decode(tokens[0][inputs["input_ids"].shape[1]:],
                                    skip_special_tokens=True)
            out.write(json.dumps({"id": item["id"], "output": text}) + "\n")


def main(job_path):
    with open(job_path, encoding="utf-8") as handle:
        job = json.load(handle)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    report = Reporter(job["events"])
    device = _device(torch)
    versions = {name: metadata.version(name) for name in VERSIONS}
    versions["python"] = platform.python_version()
    report.emit({"event": "start", "engine": "torch", "device": device, "versions": versions})
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(job["model"])
    model = AutoModelForCausalLM.from_pretrained(job["model"], dtype=dtype,
                                                 use_safetensors=True)
    if job["train"]:
        model, stopped = train(job, model, tokenizer, device, dtype, report)
        if stopped:
            report.close()
            return
    score(job, model, tokenizer, device)
    report.emit({"event": "done"})
    report.close()


def merge(model, adapter, out):
    """Write MODEL with the PEFT adapter at ADAPTER merged in to OUT, as safetensors in the base's
    own dtype, with its tokenizer."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    base = AutoModelForCausalLM.from_pretrained(model, dtype="auto", use_safetensors=True)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.save_pretrained(out, safe_serialization=True)
    AutoTokenizer.from_pretrained(model).save_pretrained(out)


if __name__ == "__main__":
    if sys.argv[1] == "--merge":
        merge(*sys.argv[2:5])
    else:
        main(sys.argv[1])
