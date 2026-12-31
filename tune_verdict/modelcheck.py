# SPDX-License-Identifier: Apache-2.0
"""tune-verdict check: what a local model folder holds and what would stop a run, read from its
files without loading the weights."""
import json
import math
import os
import re
import struct
from pathlib import Path

from .engine import KNOBS

CHECK_FORMAT = "tune-verdict-check/1"
HEADER_CAP = 25 * 1024 * 1024  # a safetensors header longer than this is refused
JSON_CAP = 64 * 1024 * 1024  # config and tokenizer files are read whole
CARD_CAP = 1024 * 1024  # the model card's front matter is read from its first MiB
PICKLE = (".bin", ".pt", ".pth", ".pkl", ".pickle", ".ckpt")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "tokenizer_config.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json", "added_tokens.json")
LEVELS = ("problem", "warning", "note")
BLOCK = re.compile(r"(?:^|\.)layers\.(\d+)\.")
MEMORY_KNOBS = ("fine_tune_type", "rank", "layers", "batch_size", "max_seq_length",
                "grad_checkpoint")
# MLX LoRA training memory. Fitted by least squares on mlx-lm's measured peaks of Gemma 3 270M
# (8-bit) and SmolLM2-135M (bf16), 20 runs, then tested on Qwen3-4B (4-bit), which the fit never
# saw: all 7 of its measured peaks fell inside the range (mlx 0.32.5, mlx-lm 0.32.2, Apple M4 Pro).
FIXED = 234988000  # bytes the MLX runtime holds whatever the run
PER_VOCAB = 5.34903  # bytes per token per vocabulary entry: the logits and their gradient
PER_WIDTH = 22.3076  # bytes per token per adapted layer per (hidden + intermediate)
PER_HIDDEN_KEPT = 20.3039  # with grad checkpointing: bytes per token per layer per hidden
LOW, HIGH = 0.615, 1.379  # measured / estimate on the fit runs, widened by 10% at each end
STATE = 16  # bytes per trainable parameter: fp32 value, gradient and two Adam moments


class CheckError(ValueError):
    """A model path that cannot be checked at all."""


def _json(path):
    """A JSON file's content, or None when the file is not there. ValueError when unreadable."""
    if not path.is_file():
        return None
    if path.stat().st_size > JSON_CAP:
        raise ValueError("larger than 64 MiB")
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def read_header(path):
    """The tensors of a safetensors file, from its header only: name -> (dtype, shape, bytes,
    elements). Checks the header's length and that every tensor lies inside the file."""
    size = path.stat().st_size
    with open(path, "rb") as handle:
        length = header_length(handle.read(8), size)
        return header_tensors(handle.read(length), length, size)


def header_length(head, size):
    """The header length the first 8 bytes of a safetensors file of SIZE bytes give."""
    if len(head) < 8:
        raise ValueError("shorter than a safetensors header")
    length = struct.unpack("<Q", head[:8])[0]
    if length > HEADER_CAP or 8 + length > size:
        raise ValueError("a header of %d bytes cannot be right" % length)
    return length


def header_tensors(raw, length, size):
    """The tensors of the LENGTH-byte header RAW of a safetensors file of SIZE bytes."""
    try:
        if len(raw) != length:
            raise ValueError
        header = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise ValueError("the header is not JSON")
    if not isinstance(header, dict):
        raise ValueError("the header is not a JSON object")
    room = size - 8 - length
    tensors = {}
    for name, tensor in header.items():
        if name == "__metadata__":
            continue
        try:
            dtype, shape, (start, end) = tensor["dtype"], tensor["shape"], tensor["data_offsets"]
            ok = (isinstance(dtype, str) and all(isinstance(d, int) and d >= 0 for d in shape)
                  and all(isinstance(o, int) for o in (start, end)) and 0 <= start <= end <= room)
        except (TypeError, KeyError, ValueError):
            ok = False
        if not ok:
            raise ValueError("tensor %r has no proper dtype, shape and place in the file" % name)
        tensors[name] = (dtype, shape, end - start, math.prod(shape))
    return tensors


def architecture(config):
    """What config.json says about the model; for a multimodal model, its text part."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config

    def get(*keys):
        return next((src[k] for src in (text, config) for k in keys if k in src), None)

    hidden, heads = get("hidden_size", "n_embd", "d_model"), get("num_attention_heads", "n_head")
    head_dim = get("head_dim")
    if head_dim is None and isinstance(hidden, int) and isinstance(heads, int) and heads:
        head_dim = hidden // heads
    return {"model_type": config.get("model_type"), "architectures": config.get("architectures") or [],
            "multimodal": text is not config, "layers": get("num_hidden_layers", "n_layer"),
            "hidden_size": hidden, "intermediate_size": get("intermediate_size"), "heads": heads,
            "kv_heads": get("num_key_value_heads") or heads, "head_dim": head_dim,
            "vocab_size": get("vocab_size"), "context": get("max_position_embeddings", "n_positions"),
            "tied_embeddings": get("tie_word_embeddings"), "dtype": get("dtype", "torch_dtype"),
            "experts": get("num_experts", "num_local_experts", "n_routed_experts"),
            "experts_per_token": get("num_experts_per_tok"), "sliding_window": get("sliding_window")}


def _quantization(config):
    """MLX's quantization record, {"bits", "group_size", ...} with per-module overrides, or None."""
    quant = config.get("quantization")
    return quant if isinstance(quant, dict) and isinstance(quant.get("bits"), int) else None


def _logical(tensors, name, quant, packed):
    """The parameters a tensor holds: a packed MLX weight's unpacked count, none for the scales
    and biases of one, else its element count."""
    count, module = tensors[name][3], name.rsplit(".", 1)[0]
    if name in packed:
        own = quant.get(module)
        return count * 32 // (own["bits"] if isinstance(own, dict) and "bits" in own
                              else quant["bits"])
    if name.endswith((".scales", ".biases")) and module + ".weight" in packed:
        return 0
    return count


def _blocks(tensors, quant, packed):
    """Per block of the language model: the sum of (inputs + outputs) over its linear weights,
    which times the rank is its LoRA parameters; and whether any block has expert weights."""
    widths, experts = {}, False
    for name, (_, shape, _, _) in tensors.items():
        found = BLOCK.search(name)
        if not found or not name.endswith(".weight") or "vision" in name or "audio" in name:
            continue
        experts = experts or len(shape) == 3
        if len(shape) == 2:
            outputs, inputs = shape
            if name in packed:
                own = quant.get(name[:-len(".weight")])
                inputs = inputs * 32 // (own["bits"] if isinstance(own, dict) and "bits" in own
                                         else quant["bits"])
            block = int(found.group(1))
            widths[block] = widths.get(block, 0) + outputs + inputs
    return widths, experts


def weights(source, config, add):
    """The safetensors weights: files, stored bytes per dtype, parameters and bits per weight;
    and, for the memory estimate, the blocks' linear widths."""
    stored = [f for f in source.files if f.endswith(".safetensors")]
    shards = stored
    if "model.safetensors.index.json" in source.files:
        try:
            listed = sorted(set(source.json("model.safetensors.index.json")["weight_map"].values()))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            add("problem", "bad-index", "model.safetensors.index.json has no weight_map to read.")
            listed = stored
        for name in listed:
            if name not in stored:
                add("problem", "missing-shard", "%s is in the index but not among the files." % name)
        shards = [s for s in listed if s in stored]
    tensors = {}
    for name in shards:
        try:
            tensors.update(source.header(name))
        except (OSError, ValueError) as exc:
            add("problem", "bad-header", "%s: %s." % (name, exc))
    quant = _quantization(config)
    packed = {n for n, t in tensors.items() if quant and n.endswith(".weight") and t[0] == "U32"
              and n[:-len("weight")] + "scales" in tensors}
    params = sum(_logical(tensors, name, quant, packed) for name in tensors)
    method = config.get("quantization_config", {}).get("quant_method") \
        if isinstance(config.get("quantization_config"), dict) else None
    if method and not quant:
        add("note", "packed", "The weights are quantized with %s and stored packed, so the "
            "parameter count is not given." % method)
        params = None
    embed = next((n for n in tensors if n.endswith("embed_tokens.weight")), None)
    head = _logical(tensors, "lm_head.weight", quant, packed) if "lm_head.weight" in tensors else 0
    if params and embed and head == _logical(tensors, embed, quant, packed):
        add("note", "lm-head-stored", "The output layer (lm_head, %s parameters) is stored as well "
            "as the input embeddings, with the same shape. A count for a model that ties the two "
            "leaves it out." % format(head, ","))
    dtypes = {}
    for dtype, _, size, _ in tensors.values():
        dtypes[dtype] = dtypes.get(dtype, 0) + size
    total = sum(dtypes.values())
    blocks = _blocks(tensors, quant, packed)
    return blocks, {"files": shards, "tensors": len(tensors), "bytes": total,
            "dtypes": dict(sorted(dtypes.items())), "parameters": params if tensors else None,
            "bits_per_weight": round(8 * total / params, 3) if tensors and params else None,
            "quantization": ({k: quant[k] for k in ("bits", "group_size", "mode") if k in quant}
                             if quant else method)}


def tokenizer(source, vocab_size, add):
    """Tokenizer files, where the chat template is, and the largest token id."""
    present = [f for f in TOKENIZER_FILES if f in source.files]
    template = next((f for f in ("chat_template.jinja", "chat_template.json")
                     if f in source.files), None)
    try:
        settings = source.json("tokenizer_config.json")
    except (OSError, ValueError):
        settings = None
        add("warning", "bad-tokenizer-config", "tokenizer_config.json cannot be read as JSON.")
    if template is None and isinstance(settings, dict) and settings.get("chat_template"):
        template = "tokenizer_config.json"
    largest, added = None, []
    try:
        spec = source.json("tokenizer.json") if source.reads_tokenizer else None
        if not source.reads_tokenizer and "tokenizer.json" in source.files:
            add("note", "tokenizer-not-read", "tokenizer.json is not downloaded from the Hub, so "
                "token ids are not checked against the embedding rows.")
        if spec is not None:
            vocab = spec["model"]["vocab"]
            ids = vocab.values() if isinstance(vocab, dict) else range(len(vocab))
            largest = max((i for i in ids if isinstance(i, int)), default=None)
            added = [(t["id"], t["content"]) for t in spec.get("added_tokens", [])
                     if isinstance(t, dict) and isinstance(t.get("id"), int)]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        add("warning", "bad-tokenizer", "tokenizer.json cannot be read.")
    if not present:
        add("problem", "no-tokenizer", "No tokenizer files (tokenizer.json, tokenizer.model, ...).")
    if template is None:
        add("warning", "no-chat-template", "No chat template: chat-format training data and eval "
            "items with messages cannot be used. Use completions or text data and prompt items.")
    rows = vocab_size if isinstance(vocab_size, int) else None
    if rows is not None and largest is not None and largest >= rows:
        add("problem", "tokens-past-embeddings", "The tokenizer's vocabulary goes to token id %d, "
            "but config.json gives the model %d embedding rows: ordinary text can hit a token "
            "the model has no row for." % (largest, rows))
    beyond = sorted(t for t in added if rows is not None and t[0] >= rows)
    if beyond:
        add("note", "added-tokens-past-embeddings", "Added tokens with no embedding row: %s. Text "
            "that holds them cannot go into the model." % ", ".join(
                "%s (%d)" % (content, i) for i, content in beyond[:5])
            + (" and %d more" % (len(beyond) - 5) if len(beyond) > 5 else ""))
    return {"files": present, "chat_template": template, "largest_token_id": largest,
            "added_tokens": len(added)}


def _front_matter(card):
    """Top-level license keys from a model card's YAML front matter (a list keeps its first item)."""
    lines = card.split("\n")
    if not lines or lines[0].strip() != "---":
        return {}
    found, last = {}, None
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if line[:1] not in (" ", "\t", "-") and ":" in line:
            key, value = (part.strip() for part in line.split(":", 1))
            last = key if key in ("license", "license_name", "license_link") else None
            if last and value:
                found[last] = value.strip("'\"")
        elif last and line.strip().startswith("- ") and last not in found:
            found[last] = line.strip()[2:].strip().strip("'\"")
    return found


def license_info(source, add):
    """The license the model card names, and any license file."""
    card = source.card()
    found = [f for f in source.files if f.upper().startswith(("LICENSE", "LICENCE", "COPYING"))]
    if not card.get("license") and not found:
        add("note", "no-license", "No license in a model card or a LICENSE file here. Check where "
            "the model came from before you use or share what you tune.")
    elif card.get("license") == "other":
        add("note", "license-other", "The model card's license is \"other\"%s: read its terms."
            % (" (%s)" % card["license_link"] if card.get("license_link") else ""))
    return {"id": card.get("license"), "name": card.get("license_name"),
            "link": card.get("license_link"), "files": found}


def _machine():
    """This machine's memory in bytes, or None."""
    if os.name == "nt":
        from . import windows
        return windows.memory()
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        return None


def kv_cache(config, shape):
    """The inference key-value cache at batch 1: for 1,000 tokens and at the full context, with
    every token in every layer. Layers with a sliding window are counted in full too: while MLX
    reads a prompt it keeps every token of the chunk in them."""
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    layers, kv_heads, head_dim = shape["layers"], shape["kv_heads"], shape["head_dim"]
    if not all(isinstance(v, int) and v > 0 for v in (layers, kv_heads, head_dim)):
        return None
    size = 4 if str(shape["dtype"]) in ("float32", "torch.float32") else 2
    window = text.get("sliding_window")
    window = window if isinstance(window, int) and window > 0 \
        and text.get("use_sliding_window") is not False else None
    types = text.get("layer_types")
    if isinstance(types, list) and len(types) == layers:
        sliding = sum(t == "sliding_attention" for t in types) if window else 0
    else:
        sliding = layers if window else 0
    per = 2 * kv_heads * head_dim * size  # a key and a value per token per layer

    def held(tokens):
        return per * layers * tokens

    context = shape["context"] if isinstance(shape["context"], int) else None
    return {"per_1000_tokens": held(1000), "context": context,
            "full_context": held(context) if context else None,
            "sliding_layers": sliding, "window": window, "bytes_per_value": size}


def training_memory(shape, held, blocks, knobs, add):
    """MLX LoRA training's peak memory for a batch that fills max_seq_length, as a range; None,
    with a note saying why, when it cannot be estimated."""
    widths, experts = blocks

    def skip(why):
        add("note", "memory-not-estimated", "Training memory is not estimated: %s." % why)

    if knobs["fine_tune_type"] != "lora":
        return skip("the estimate is for LoRA only, not %s" % knobs["fine_tune_type"])
    if experts:
        return skip("it is not made for models with experts")
    sizes = shape and [shape[k] for k in ("layers", "hidden_size", "intermediate_size",
                                          "vocab_size")]
    if not sizes or not all(isinstance(v, int) and v > 0 for v in sizes) or not widths \
            or not held["parameters"]:
        return skip("config.json or the weights do not give the sizes it needs")
    count, hidden, inner, vocab = sizes
    layers = count if knobs["layers"] == -1 else knobs["layers"]
    if layers > count:
        add("problem", "layers-past-model", "--layers %d, but the model has %d layers: the MLX "
            "engine refuses to train more layers than there are." % (layers, count))
        return None
    trainable = knobs["rank"] * sum(widths.get(b, 0) for b in range(count - layers, count))
    tokens = knobs["batch_size"] * knobs["max_seq_length"]
    if knobs["grad_checkpoint"]:
        per_token = PER_VOCAB * vocab + PER_WIDTH * (hidden + inner) \
            + layers * PER_HIDDEN_KEPT * hidden
    else:
        per_token = PER_VOCAB * vocab + layers * PER_WIDTH * (hidden + inner)
    estimate = held["bytes"] + trainable * STATE + FIXED + tokens * per_token
    return {"engine": "mlx", **{k: knobs[k] for k in MEMORY_KNOBS}, "layers": layers,
            "tokens": tokens, "weights": held["bytes"], "trainable": trainable,
            "training_state": trainable * STATE, "fixed": FIXED,
            "per_token": round(per_token), "activations": round(tokens * per_token),
            "estimate": round(estimate), "low": round(estimate * LOW),
            "high": round(estimate * HIGH)}


class Folder:
    """A local model folder: its top-level files, read from disk."""
    reads_tokenizer = True
    denied = None
    about = None

    def __init__(self, path):
        self.root = Path(path)
        if not self.root.is_dir():
            raise CheckError("%s is not a folder" % path)
        self.files = sorted(p.name for p in self.root.iterdir() if p.is_file())

    def json(self, name):
        return _json(self.root / name)

    def header(self, name):
        return read_header(self.root / name)

    def card(self):
        """The license keys of the model card's front matter."""
        if "README.md" not in self.files:
            return {}
        with open(self.root / "README.md", encoding="utf-8", errors="replace") as handle:
            return _front_matter(handle.read(CARD_CAP))


def check(path, knobs=None, source=None):
    """The tune-verdict-check/1 object for the model folder PATH, or for SOURCE (a Hugging Face
    repo) when given, with the memory estimate for a run with KNOBS (the run defaults for any
    not given)."""
    knobs = {k: (knobs or {}).get(k, KNOBS[k]) for k in MEMORY_KNOBS}
    source = source or Folder(path)
    findings = []

    def add(level, code, message):
        findings.append({"level": level, "code": code, "message": message})

    result = {"format": CHECK_FORMAT, "model": str(path), "source": source.about,
              "architecture": None, "weights": None, "tokenizer": None, "license": None,
              "memory": None, "findings": findings}
    if source.denied:
        add("problem", "gated-repo", source.denied)
        result["license"] = license_info(source, add)
        findings.sort(key=lambda f: LEVELS.index(f["level"]))
        return dict(result, ok=False)
    files = source.files
    config = {}
    try:
        config = source.json("config.json")
        if config is None:
            add("problem", "no-config", "No config.json: the engines cannot build the model.")
        elif not isinstance(config, dict):
            add("problem", "bad-config", "config.json is not a JSON object.")
    except (OSError, ValueError):
        add("problem", "bad-config", "config.json cannot be read as JSON.")
    config = config if isinstance(config, dict) else {}
    shape = architecture(config) if config else None
    blocks, held = weights(source, config, add)
    pickles = [f for f in files if f.lower().endswith(PICKLE)]
    if not held["files"] and pickles:
        add("problem", "pickle-weights", "The weights are only in pickle files (%s). Loading a "
            "pickle runs the code inside it, and tune-verdict trains safetensors only."
            % ", ".join(pickles))
    elif not held["files"]:
        add("problem", "no-weights", "No safetensors weights.")
    elif pickles:
        add("warning", "pickle-file", "Pickle files beside the weights (%s). tune-verdict does "
            "not load them; loading one runs the code inside it." % ", ".join(pickles))
    if any(f.lower().endswith(".gguf") for f in files):
        add("note", "gguf", "GGUF files are for inference engines; tune-verdict trains the "
            "safetensors weights.")
    remote = [name for name in ("config.json", "tokenizer_config.json")
              if isinstance(_quiet(source, name), dict) and "auto_map" in _quiet(source, name)]
    if remote:
        add("warning", "remote-code", "auto_map in %s: the model ships its own Python code. "
            "tune-verdict never runs it, so the engines load this model only if they know its "
            "model type (%s) themselves." % (" and ".join(remote),
                                             (shape or {}).get("model_type") or "none given"))
    scripts = [f for f in files if f.endswith(".py")]
    if scripts:
        add("warning", "python-files", "Python files in the model folder (%s). tune-verdict never "
            "runs them." % ", ".join(scripts))
    words = tokenizer(source, shape["vocab_size"] if shape else None, add)
    terms = license_info(source, add)
    machine = _machine()
    training = training_memory(shape, held, blocks, knobs, add) if held["files"] else None
    if training and machine and training["high"] > machine:
        add("warning", "may-not-fit", "A batch that fills --max-seq-length %d may need up to %s "
            "(estimate %s), more than this machine's %s. Shorter data needs less. To bring it "
            "down: --max-seq-length (the longest example needs no more), --batch-size, "
            "--grad-checkpoint, --layers." % (knobs["max_seq_length"], _size(training["high"]),
                                              _size(training["estimate"]), _size(machine)))
    memory = {"machine": machine, "training": training,
              "kv_cache": kv_cache(config, shape) if shape else None}
    findings.sort(key=lambda f: LEVELS.index(f["level"]))
    return dict(result, architecture=shape, weights=held, tokenizer=words, license=terms,
                memory=memory, ok=not any(f["level"] == "problem" for f in findings))


def _quiet(source, name):
    try:
        return source.json(name) if name in source.files else None
    except (OSError, ValueError):
        return None


def _size(count):
    for unit, step in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if count >= step:
            return "%.1f %s" % (count / step, unit)
    return "%d B" % count


def render(result):
    """The check as text."""
    hub = result["source"]
    lines = ["Model: %s" % result["model"] + (" on %s at commit %s" % (hub["endpoint"], hub["revision"])
                                               if hub else "")]
    a = result["architecture"]
    if a:
        shape = [("%s layers" % a["layers"]) if a["layers"] else None,
                 ("hidden %s" % a["hidden_size"]) if a["hidden_size"] else None,
                 ("%s heads (%s key-value)" % (a["heads"], a["kv_heads"])) if a["heads"] else None,
                 ("head size %s" % a["head_dim"]) if a["head_dim"] else None,
                 ("MLP %s" % a["intermediate_size"]) if a["intermediate_size"] else None,
                 ("%s experts, %s per token" % (a["experts"], a["experts_per_token"] or "?"))
                 if a["experts"] else None]
        more = [("vocabulary %s" % a["vocab_size"]) if a["vocab_size"] else None,
                ("context %s" % a["context"]) if a["context"] else None,
                ("sliding window %s" % a["sliding_window"]) if a["sliding_window"] else None,
                ("dtype %s" % a["dtype"]) if a["dtype"] else None,
                {True: "tied embeddings", False: "untied embeddings"}.get(a["tied_embeddings"]),
                "text part of a multimodal model" if a["multimodal"] else None]
        lines.append("  %s (%s)" % (a["model_type"] or "no model_type",
                                    ", ".join(a["architectures"]) or "no architectures"))
        lines += ["  " + ", ".join(x for x in part if x) for part in (shape, more)
                  if any(part)]
    w = result["weights"] or {"files": []}
    if w["files"]:
        count = format(w["parameters"], ",") + " parameters" if w["parameters"] else \
            "parameters not counted"
        quant = w["quantization"]
        lines.append("Weights: %s in %d file%s, %s (%s)%s%s" % (
            count, len(w["files"]), "" if len(w["files"]) == 1 else "s", _size(w["bytes"]),
            ", ".join("%s %s" % (k, _size(v)) for k, v in w["dtypes"].items()),
            ", %s bits per weight" % w["bits_per_weight"] if w["bits_per_weight"] else "",
            (", MLX %d-bit, groups of %s" % (quant["bits"], quant.get("group_size", "?"))
             if isinstance(quant, dict) else ", %s" % quant if quant else "")))
    t = result["tokenizer"]
    if t:
        lines.append("Tokenizer: %s; chat template %s" % (
            ", ".join(t["files"]) or "no files",
            "in %s" % t["chat_template"] if t["chat_template"] else "not found"))
    terms = result["license"]
    named = [x for x in (terms["id"], terms["name"], terms["link"]) if x]
    lines.append("License: %s" % (" ".join(named) if named else "not in a model card")
                 + ("; files: %s" % ", ".join(terms["files"]) if terms["files"] else ""))
    m = result["memory"] or {"training": None, "kv_cache": None}
    t = m["training"]
    if t:
        lines.append("Memory to train (MLX, LoRA rank %d on %d layer%s, batch %d x %s tokens%s): "
                     "%s to %s, estimate %s" % (
                         t["rank"], t["layers"], "" if t["layers"] == 1 else "s", t["batch_size"],
                         format(t["max_seq_length"], ","),
                         ", grad checkpoint" if t["grad_checkpoint"] else "", _size(t["low"]),
                         _size(t["high"]), _size(t["estimate"])))
        lines.append("  weights %s, LoRA state %s (%s trainable), activations %s (%s a token), "
                     "fixed %s" % (_size(t["weights"]), _size(t["training_state"]),
                                   format(t["trainable"], ","), _size(t["activations"]),
                                   _size(t["per_token"]), _size(t["fixed"])))
    kv = m["kv_cache"]
    if kv:
        lines.append("KV cache to generate: %s per 1,000 tokens%s%s" % (
            _size(kv["per_1000_tokens"]),
            ", %s at the full context of %s" % (_size(kv["full_context"]),
                                                 format(kv["context"], ","))
            if kv["full_context"] else "",
            "; %d of %d layers have a window of %s, counted in full" % (
                kv["sliding_layers"], a["layers"], format(kv["window"], ","))
            if kv["sliding_layers"] else ""))
    for f in result["findings"]:
        lines.append("%-8s %s: %s" % (f["level"], f["code"], f["message"]))
    problems = sum(f["level"] == "problem" for f in result["findings"])
    lines.append("%d problem%s: %s" % (problems, "" if problems == 1 else "s",
                                       "fix before a run." if problems else
                                       "nothing found that stops a run."))
    return "\n".join(lines) + "\n"
