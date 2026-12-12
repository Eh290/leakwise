"""Export a trained run to ONNX (fp32) plus a dynamic int8 copy for fast CPU scanning.
usage: export_onnx.py RUN_DIR"""
import json, os, shutil, sys

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

RUN = sys.argv[1]
src = os.path.join(RUN, "model")
out = os.path.join(RUN, "onnx")
os.makedirs(out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(src)
model = AutoModelForSequenceClassification.from_pretrained(src).eval()
enc = tok(["file: .py src\n\n>> password = 'x'\n"], return_tensors="pt")
torch.onnx.export(model, (enc["input_ids"], enc["attention_mask"]), os.path.join(out, "model.onnx"),
                  input_names=["input_ids", "attention_mask"], output_names=["logits"],
                  dynamic_axes={"input_ids": {0: "b", 1: "t"}, "attention_mask": {0: "b", 1: "t"}, "logits": {0: "b"}},
                  opset_version=17, dynamo=False)
from onnxruntime.quantization import QuantType, quantize_dynamic
# reduce_range + per_channel: without them int8 scores are wrong on CPUs without VNNI (e.g. AVX2-only Xeons)
quantize_dynamic(os.path.join(out, "model.onnx"), os.path.join(out, "model.int8.onnx"), weight_type=QuantType.QInt8,
                 reduce_range=True, per_channel=True)
tok.save_pretrained(out)
shutil.copy(os.path.join(RUN, "leakwise.json"), out)
print({f: round(os.path.getsize(os.path.join(out, f)) / 1e6, 1) for f in os.listdir(out) if f.endswith(".onnx")})
