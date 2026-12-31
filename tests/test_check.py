# SPDX-License-Identifier: Apache-2.0
"""tune-verdict check: what a model folder holds, read from its files, and what stops a run."""
import json
import math
import os
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    from fixtures import ROOT, call
    from test_mcp import tool
except ImportError:  # loaded by id from the repository root
    from tests.fixtures import ROOT, call
    from tests.test_mcp import tool
from tune_verdict import mcp, modelcheck
from tune_verdict.modelcheck import CHECK_FORMAT, read_header

BYTES = {"BF16": 2, "F16": 2, "F32": 4, "U32": 4, "U8": 1}
CONFIG = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 1,
          "hidden_size": 8, "intermediate_size": 12, "num_attention_heads": 2,
          "num_key_value_heads": 1, "vocab_size": 16, "max_position_embeddings": 64,
          "tie_word_embeddings": True, "torch_dtype": "bfloat16"}
# One layer of the model above, by hand: embeddings 16x8, q and o 8x8, k and v 4x8 (one key-value
# head of size 4), gate and up 12x8, down 8x12, two layer norms and the final norm of 8.
SHAPES = {"model.embed_tokens.weight": [16, 8],
          "model.layers.0.self_attn.q_proj.weight": [8, 8],
          "model.layers.0.self_attn.k_proj.weight": [4, 8],
          "model.layers.0.self_attn.v_proj.weight": [4, 8],
          "model.layers.0.self_attn.o_proj.weight": [8, 8],
          "model.layers.0.mlp.gate_proj.weight": [12, 8],
          "model.layers.0.mlp.up_proj.weight": [12, 8],
          "model.layers.0.mlp.down_proj.weight": [8, 12],
          "model.layers.0.input_layernorm.weight": [8],
          "model.layers.0.post_attention_layernorm.weight": [8],
          "model.norm.weight": [8]}
PARAMETERS = 128 + 64 + 32 + 32 + 64 + 96 + 96 + 96 + 8 + 8 + 8  # 632
ONE = ("--layers", "1")  # the small model has one layer; the run default is 16
MEMORY = Path(__file__).with_name("data") / "memory"


def check(path, knobs=None):
    return modelcheck.check(path, dict({"layers": 1}, **(knobs or {})))


def write_tensors(path, tensors, extra=b""):
    """A safetensors file: the header, then zeros for the data. tensors: name -> (dtype, shape)."""
    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * BYTES[dtype]
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + size]}
        offset += size
    blob = json.dumps(header).encode()
    with open(path, "wb") as handle:
        handle.write(struct.pack("<Q", len(blob)) + blob + bytes(offset) + extra)


def tokenizer_json(size, added=()):
    return {"model": {"type": "BPE", "vocab": {"t%d" % i: i for i in range(size)}},
            "added_tokens": [{"id": i, "content": c, "special": True} for i, c in added]}


class Folder(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="tune-verdict-check-"))
        self.addCleanup(shutil.rmtree, self.dir, True)

    def model(self, config=CONFIG, tensors=None, template="jinja", tokens=16, card=None):
        """A complete small model folder; each test then breaks or changes one thing."""
        self.put("config.json", config)
        write_tensors(self.dir / "model.safetensors",
                      tensors or {n: ("BF16", s) for n, s in SHAPES.items()})
        self.put("tokenizer.json", tokenizer_json(tokens))
        self.put("tokenizer_config.json",
                 {"chat_template": "{{ messages }}"} if template == "config" else {})
        if template == "jinja":
            (self.dir / "chat_template.jinja").write_text("{{ messages }}")
        if card is not None:
            (self.dir / "README.md").write_text(card)
        return str(self.dir)

    def put(self, name, value):
        (self.dir / name).write_text(json.dumps(value))

    def codes(self, result, level):
        return [f["code"] for f in result["findings"] if f["level"] == level]


class WeightsTest(Folder):

    def test_a_plain_folder_is_counted_from_its_header(self):
        result = check(self.model())
        w = result["weights"]
        self.assertEqual(w["parameters"], PARAMETERS)
        self.assertEqual((w["bytes"], w["dtypes"]), (2 * PARAMETERS, {"BF16": 2 * PARAMETERS}))
        self.assertEqual((w["bits_per_weight"], w["files"], w["tensors"]),
                         (16.0, ["model.safetensors"], len(SHAPES)))
        self.assertEqual((result["format"], result["ok"]), (CHECK_FORMAT, True))
        self.assertEqual([f["code"] for f in result["findings"]], ["no-license"])

    def test_only_the_header_is_read(self):
        path = self.dir / "big.safetensors"
        write_tensors(path, {"w": ("F32", [4])})
        blob = json.dumps({"w": {"dtype": "F32", "shape": [1 << 32], "data_offsets":
                                 [0, 1 << 34]}}).encode()
        with open(path, "wb") as handle:  # a sparse 16 GiB file
            handle.write(struct.pack("<Q", len(blob)) + blob)
            handle.truncate(8 + len(blob) + (1 << 34))
        with open(path, "rb") as handle:
            with mock.patch.object(modelcheck, "open", create=True) as opened:
                opened.return_value.__enter__.return_value = handle
                self.assertEqual(read_header(path), {"w": ("F32", [1 << 32], 1 << 34, 1 << 32)})
            self.assertEqual(handle.tell(), 8 + len(blob))  # where the reading stopped

    def test_a_sharded_folder_reads_every_shard_in_the_index(self):
        self.model()
        names = sorted(SHAPES)
        first, second = names[:5], names[5:]
        os.remove(self.dir / "model.safetensors")
        for shard, part in (("model-00001-of-00002.safetensors", first),
                            ("model-00002-of-00002.safetensors", second)):
            write_tensors(self.dir / shard, {n: ("BF16", SHAPES[n]) for n in part})
        self.put("model.safetensors.index.json", {"weight_map": dict(
            [(n, "model-00001-of-00002.safetensors") for n in first]
            + [(n, "model-00002-of-00002.safetensors") for n in second])})
        result = check(str(self.dir))
        self.assertEqual(result["weights"]["parameters"], PARAMETERS)
        self.assertEqual(len(result["weights"]["files"]), 2)
        self.assertTrue(result["ok"])

    def test_mlx_packed_weights_count_as_their_parameters(self):
        # 4-bit in groups of 4: an 8-wide row packs into one uint32 and has two scales and two
        # biases. The down projection is 8-bit by its own entry: a 12-wide row is three uint32s.
        quant = {"bits": 4, "group_size": 4,
                 "model.layers.0.mlp.down_proj": {"bits": 8, "group_size": 4}}
        tensors = {}
        for name, shape in SHAPES.items():
            module = name[:-len(".weight")]
            if len(shape) == 1:
                tensors[name] = ("BF16", shape)
                continue
            bits = 8 if "down_proj" in name else 4
            tensors[name] = ("U32", [shape[0], shape[1] * bits // 32])
            tensors[module + ".scales"] = ("BF16", [shape[0], shape[1] // 4])
            tensors[module + ".biases"] = ("BF16", [shape[0], shape[1] // 4])
        result = check(self.model(dict(CONFIG, quantization=quant), tensors))
        w = result["weights"]
        self.assertEqual(w["parameters"], PARAMETERS)
        stored = sum(math.prod(s) * BYTES[d] for d, s in tensors.values())
        self.assertEqual(w["bits_per_weight"], round(8 * stored / PARAMETERS, 3))
        self.assertEqual(w["quantization"], {"bits": 4, "group_size": 4})

    def test_other_packed_formats_are_not_counted(self):
        config = dict(CONFIG, quantization_config={"quant_method": "gptq", "bits": 4})
        result = check(self.model(config))
        self.assertIsNone(result["weights"]["parameters"])
        self.assertIn("packed", self.codes(result, "note"))

    def test_a_stored_output_layer_is_named(self):
        tensors = {n: ("BF16", s) for n, s in SHAPES.items()}
        tensors["lm_head.weight"] = ("BF16", [16, 8])
        result = check(self.model(tensors=tensors))
        self.assertEqual(result["weights"]["parameters"], PARAMETERS + 128)
        self.assertIn("lm-head-stored", self.codes(result, "note"))


class ProblemTest(Folder):

    def assert_problem(self, code):
        result = check(str(self.dir))
        self.assertIn(code, self.codes(result, "problem"))
        self.assertFalse(result["ok"])
        exit_code, out, _ = call("check", *ONE, str(self.dir))
        self.assertEqual(exit_code, 1)
        self.assertIn("problem  %s: " % code, out)

    def test_no_config(self):
        self.model()
        os.remove(self.dir / "config.json")
        self.assert_problem("no-config")

    def test_no_weights(self):
        self.model()
        os.remove(self.dir / "model.safetensors")
        self.assert_problem("no-weights")

    def test_pickle_weights_only(self):
        self.model()
        os.remove(self.dir / "model.safetensors")
        (self.dir / "pytorch_model.bin").write_bytes(b"\x80\x04N.")
        self.assert_problem("pickle-weights")

    def test_a_shard_missing_from_the_folder(self):
        self.model()
        self.put("model.safetensors.index.json", {"weight_map": {
            "a": "model.safetensors", "b": "model-00002-of-00002.safetensors"}})
        self.assert_problem("missing-shard")

    def test_broken_headers(self):
        cases = {"length": struct.pack("<Q", 1 << 40) + b"{}",
                 "json": struct.pack("<Q", 3) + b"{{{",
                 "place": struct.pack("<Q", 61) + json.dumps({"w": {
                     "dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode().ljust(61)}
        self.model()
        for name, blob in cases.items():
            with self.subTest(name):
                (self.dir / "model.safetensors").write_bytes(blob)
                self.assert_problem("bad-header")

    def test_ordinary_tokens_past_the_embeddings(self):
        self.model(tokens=17)
        self.assert_problem("tokens-past-embeddings")

    def test_a_folder_that_is_not_there(self):
        exit_code, _, err = call("check", str(self.dir / "nothing"))
        self.assertEqual(exit_code, 2)
        self.assertIn("is not a folder", err)


class WarningTest(Folder):

    def assert_warning(self, code):
        result = check(str(self.dir))
        self.assertIn(code, self.codes(result, "warning"))
        self.assertTrue(result["ok"])
        self.assertEqual(call("check", *ONE, str(self.dir))[0], 0)

    def test_no_chat_template(self):
        self.model(template=None)
        self.assert_warning("no-chat-template")

    def test_remote_code(self):
        self.model(dict(CONFIG, auto_map={"AutoModelForCausalLM": "modeling.Model"}))
        self.assert_warning("remote-code")

    def test_python_files(self):
        self.model()
        (self.dir / "modeling.py").write_text("raise SystemExit\n")
        self.assert_warning("python-files")

    def test_a_pickle_beside_the_safetensors(self):
        self.model()
        (self.dir / "training_args.bin").write_bytes(b"\x80\x04N.")
        self.assert_warning("pickle-file")

    def test_added_tokens_past_the_embeddings_are_a_note(self):
        self.model()
        self.put("tokenizer.json", tokenizer_json(16, [(16, "<image>")]))
        result = check(str(self.dir))
        self.assertIn("added-tokens-past-embeddings", self.codes(result, "note"))
        self.assertIn("<image> (16)", result["findings"][0]["message"])
        self.assertTrue(result["ok"])


class ReportTest(Folder):

    def test_the_architecture(self):
        a = check(self.model())["architecture"]
        self.assertEqual((a["model_type"], a["layers"], a["hidden_size"], a["heads"],
                          a["kv_heads"], a["head_dim"], a["vocab_size"], a["context"],
                          a["dtype"], a["tied_embeddings"], a["multimodal"]),
                         ("llama", 1, 8, 2, 1, 4, 16, 64, "bfloat16", True, False))

    def test_a_multimodal_model_reports_its_text_part(self):
        text = {k: v for k, v in CONFIG.items() if k not in ("model_type", "architectures")}
        config = {"model_type": "vision_llm", "architectures": ["VisionLLM"],
                  "text_config": dict(text, num_experts=8, num_experts_per_tok=2, dtype="float16")}
        a = check(self.model(config))["architecture"]
        self.assertEqual((a["model_type"], a["multimodal"], a["layers"], a["experts"],
                          a["experts_per_token"], a["dtype"]),
                         ("vision_llm", True, 1, 8, 2, "float16"))

    def test_each_place_a_chat_template_is_kept(self):
        for where, expected in (("jinja", "chat_template.jinja"),
                                ("config", "tokenizer_config.json"), (None, None)):
            with self.subTest(where):
                for name in ("chat_template.jinja", "chat_template.json"):
                    if (self.dir / name).exists():
                        os.remove(self.dir / name)
                self.assertEqual(check(self.model(template=where))["tokenizer"]["chat_template"],
                                 expected)
        self.put("chat_template.json", {"chat_template": "{{ messages }}"})
        self.assertEqual(check(str(self.dir))["tokenizer"]["chat_template"], "chat_template.json")

    def test_the_license_from_the_model_card(self):
        card = ("---\nlanguage:\n- en\nlicense: other\nlicense_name: model-license\n"
                "license_link: LICENSE\n---\n# A model\nlicense: not this one\n")
        result = check(self.model(card=card))
        self.assertEqual(result["license"], {"id": "other", "name": "model-license",
                                             "link": "LICENSE", "files": []})
        self.assertIn("license-other", self.codes(result, "note"))
        (self.dir / "README.md").write_text("---\nlicense:\n  - apache-2.0\n---\n")
        (self.dir / "LICENSE").write_text("terms\n")
        result = check(str(self.dir))
        self.assertEqual((result["license"]["id"], result["license"]["files"]),
                         ("apache-2.0", ["LICENSE"]))
        self.assertEqual(self.codes(result, "note"), [])

    def test_no_license_is_a_note(self):
        result = check(self.model(card="# A model with no front matter\n"))
        self.assertEqual(result["license"]["id"], None)
        self.assertEqual(self.codes(result, "note"), ["no-license"])


class FormatsTest(Folder):

    def test_text_json_and_mcp_say_the_same(self):
        folder = self.model(template=None)
        code, out, _ = call("check", "--json", "--rank", "2", *ONE, folder)
        self.assertEqual(code, 0)
        called = tool(mcp.Server(), "check_model", {"model": folder, "rank": 2, "layers": 1})
        self.assertFalse(called["isError"])
        self.assertEqual(called["structuredContent"], json.loads(out))
        self.assertEqual(json.loads(out)["memory"]["training"]["rank"], 2)
        text = call("check", *ONE, folder)[1]
        self.assertIn("Weights: 632 parameters in 1 file, 1.3 kB (BF16 1.3 kB), 16.0 bits per "
                      "weight\n", text)
        self.assertIn("warning  no-chat-template: ", text)
        self.assertTrue(text.endswith("0 problems: nothing found that stops a run.\n"))

    def test_mcp_refuses_a_folder_that_is_not_there(self):
        called = tool(mcp.Server(), "check_model", {"model": str(self.dir / "nothing")})
        self.assertTrue(called["isError"])

    def test_mcp_refuses_a_knob_the_command_refuses(self):
        for arguments in ({"rank": 0}, {"fine_tune_type": "qlora"}, {"batch_size": "4"}):
            with self.subTest(arguments):
                called = tool(mcp.Server(), "check_model", dict(arguments, model=self.model()))
                self.assertTrue(called["isError"])


class MemoryTest(Folder):

    def test_the_parts_add_up(self):
        # One layer: q 8+8, k 8+4, v 8+4, o 8+8, gate and up 8+12 each, down 12+8 = 116 per
        # rank. 2 x 64 tokens; a token costs PER_VOCAB x 16 + 1 layer x PER_WIDTH x (8 + 12).
        t = check(self.model(), {"rank": 2, "batch_size": 2, "max_seq_length": 64})
        t = t["memory"]["training"]
        per_token = modelcheck.PER_VOCAB * 16 + modelcheck.PER_WIDTH * 20
        estimate = 2 * PARAMETERS + 232 * 16 + modelcheck.FIXED + 128 * per_token
        self.assertEqual((t["trainable"], t["training_state"], t["tokens"], t["weights"]),
                         (232, 232 * 16, 128, 2 * PARAMETERS))
        self.assertEqual((t["per_token"], t["estimate"]), (round(per_token), round(estimate)))
        self.assertEqual((t["low"], t["high"]), (round(estimate * modelcheck.LOW),
                                                 round(estimate * modelcheck.HIGH)))
        kept = check(self.model(), {"grad_checkpoint": True})["memory"]["training"]
        self.assertEqual(kept["per_token"], round(modelcheck.PER_VOCAB * 16 + modelcheck.PER_WIDTH
                                                  * 20 + modelcheck.PER_HIDDEN_KEPT * 8))

    def test_held_out_measured_peaks_are_inside_the_range(self):
        # Qwen3-4B (MLX 4-bit) was not used to set the constants; these are mlx-lm's measured
        # peaks for its training steps at each batch, length, layers and checkpointing.
        stored = json.loads((MEMORY / "qwen3-4b-mlx-4bit-header.json").read_text())
        shutil.copy(MEMORY / "qwen3-4b-mlx-4bit-config.json", self.dir / "config.json")
        blob = json.dumps(stored["header"]).encode()
        data = max(t["data_offsets"][1] for k, t in stored["header"].items()
                   if k != "__metadata__")
        with open(self.dir / "model.safetensors", "wb") as handle:  # sparse: the header only
            handle.write(struct.pack("<Q", len(blob)) + blob)
            handle.truncate(8 + len(blob) + data)
        peaks = json.loads((MEMORY / "qwen3-4b-mlx-4bit-peaks.json").read_text())
        self.assertEqual(len(peaks), 7)
        for p in peaks:
            with self.subTest(p):
                t = modelcheck.check(str(self.dir), {
                    "batch_size": p["batch"], "max_seq_length": p["tokens"], "rank": p["rank"],
                    "layers": p["layers"], "grad_checkpoint": bool(p["ckpt"])})
                t = t["memory"]["training"]
                self.assertLessEqual(t["low"], p["peak_gb"] * 1e9)
                self.assertGreaterEqual(t["high"], p["peak_gb"] * 1e9)

    def test_the_memory_of_this_machine_is_known(self):
        self.assertGreater(modelcheck._machine(), 2 ** 30)

    def test_a_run_too_big_for_any_machine_is_a_warning(self):
        folder = self.model()
        code, out, _ = call("check", *ONE, "--batch-size", "4096", "--max-seq-length",
                            "1048576", folder)
        self.assertEqual(code, 0)
        self.assertIn("warning  may-not-fit: A batch that fills --max-seq-length 1048576 may "
                      "need up to ", out)
        self.assertIn("--max-seq-length (the longest example needs no more), --batch-size, "
                      "--grad-checkpoint, --layers.", out)
        self.assertNotIn("may-not-fit", call("check", *ONE, folder)[1])

    def test_more_layers_than_the_model_has_is_a_problem(self):
        result = modelcheck.check(self.model())
        self.assertIn("layers-past-model", self.codes(result, "problem"))
        self.assertIsNone(result["memory"]["training"])
        self.assertEqual(check(self.model(), {"layers": -1})["memory"]["training"]["layers"], 1)

    def test_what_is_not_estimated_says_why(self):
        self.assertIn("memory-not-estimated",
                      self.codes(check(self.model(), {"fine_tune_type": "dora"}), "note"))
        tensors = {n: ("BF16", s) for n, s in SHAPES.items()}
        tensors["model.layers.0.mlp.experts.weight"] = ("BF16", [2, 12, 8])
        result = check(self.model(tensors=tensors))
        self.assertIsNone(result["memory"]["training"])
        self.assertIn("models with experts", result["findings"][-1]["message"])

    def test_the_kv_cache(self):
        # 2 layers, 1 key-value head of 4, bf16: 2 x 1 x 4 x 2 = 16 bytes per token per layer.
        config = dict(CONFIG, num_hidden_layers=2, sliding_window=100,
                      layer_types=["sliding_attention", "full_attention"])
        # Sliding-window layers are counted in full: MLX keeps a whole prompt chunk in them.
        kv = check(self.model(config))["memory"]["kv_cache"]
        self.assertEqual((kv["per_1000_tokens"], kv["full_context"], kv["sliding_layers"],
                          kv["window"]), (16 * 2000, 16 * 128, 1, 100))
        off = check(self.model(dict(config, use_sliding_window=False)))["memory"]["kv_cache"]
        self.assertEqual((off["per_1000_tokens"], off["sliding_layers"], off["window"]),
                         (16 * 2000, 0, None))
        every = {k: v for k, v in config.items() if k != "layer_types"}
        self.assertEqual(check(self.model(every))["memory"]["kv_cache"]["sliding_layers"], 2)


LIVE_MLX = os.environ.get("TUNE_VERDICT_MLX_MODEL")
LIVE_TORCH = os.environ.get("TUNE_VERDICT_TORCH_MODEL")


@unittest.skipUnless(LIVE_MLX or LIVE_TORCH,
                     "needs TUNE_VERDICT_MLX_MODEL or TUNE_VERDICT_TORCH_MODEL set to a local model")
class LiveModelTest(unittest.TestCase):

    def test_the_models_the_engines_train_have_no_problem(self):
        for folder in filter(None, (LIVE_MLX, LIVE_TORCH)):
            with self.subTest(folder):
                result = check(folder)
                self.assertTrue(result["ok"], result["findings"])
                w = result["weights"]
                quant = w["quantization"]
                if isinstance(quant, dict):  # bits, plus a 16-bit scale and bias per group
                    self.assertAlmostEqual(w["bits_per_weight"],
                                           quant["bits"] + 32 / quant["group_size"], delta=0.05)

    @unittest.skipUnless(LIVE_TORCH and os.path.basename(LIVE_TORCH.rstrip("/"))
                         == "SmolLM2-135M-Instruct", "needs SmolLM2-135M-Instruct")
    def test_readme_example_is_what_the_command_prints(self):
        with open(os.path.join(ROOT, "docs", "guide.md"), encoding="utf-8") as handle:
            block = re.search(r"```console\n\$ tune-verdict check (.*?)\n(.*?)```",
                              handle.read(), re.S)
        here = os.getcwd()
        self.addCleanup(os.chdir, here)
        os.chdir(os.path.dirname(LIVE_TORCH.rstrip("/")))
        self.assertEqual(call("check", block.group(1)), (0, block.group(2), ""))

    @unittest.skipUnless(LIVE_TORCH, "needs TUNE_VERDICT_TORCH_MODEL")
    def test_the_count_is_what_transformers_counts(self):
        try:
            from transformers import AutoModelForCausalLM
        except ImportError:
            self.skipTest("needs transformers")
        model = AutoModelForCausalLM.from_pretrained(LIVE_TORCH)
        self.assertEqual(check(LIVE_TORCH)["weights"]["parameters"],
                         sum(p.numel() for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
