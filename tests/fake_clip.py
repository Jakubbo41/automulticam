"""Tiny stand-in for the CLIP ONNX files so the --ai plumbing can be tested offline."""
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from tokenizers import Tokenizer, models, pre_tokenizers


def make(dirpath):
    rng = np.random.default_rng(0)
    W = numpy_helper.from_array(rng.normal(size=(3, 512)).astype(np.float32), "W")
    axes = numpy_helper.from_array(np.array([2, 3], np.int64), "axes")
    g = helper.make_graph(
        [helper.make_node("ReduceMean", ["pixel_values", "axes"], ["m"], keepdims=0),
         helper.make_node("MatMul", ["m", "W"], ["image_embeds"])],
        "v", [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["b", 3, 224, 224])],
        [helper.make_tensor_value_info("image_embeds", TensorProto.FLOAT, ["b", 512])], [W, axes])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), f"{dirpath}/vision_model.onnx")

    E = numpy_helper.from_array(rng.normal(size=(1000, 512)).astype(np.float32), "E")
    ax1 = numpy_helper.from_array(np.array([1], np.int64), "ax1")
    g = helper.make_graph(
        [helper.make_node("Gather", ["E", "input_ids"], ["e"]),
         helper.make_node("ReduceMean", ["e", "ax1"], ["text_embeds"], keepdims=0)],
        "t", [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, "l"])],
        [helper.make_tensor_value_info("text_embeds", TensorProto.FLOAT, [1, 512])], [E, ax1])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)], ir_version=9), f"{dirpath}/text_model.onnx")

    words = sorted({w for p in __import__("automulticam.vision", fromlist=["x"]).DEFAULT_PROMPTS
                    for w in p.replace(",", " ").split()})
    vocab = {"[UNK]": 0, **{w: i + 1 for i, w in enumerate(words)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(f"{dirpath}/tokenizer.json")
