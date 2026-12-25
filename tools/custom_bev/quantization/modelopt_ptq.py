"""ModelOpt explicit Q/DQ with real six-input training samples, ONNX Runtime CPU."""

import argparse
import collections
import re
import shutil
import tempfile
from pathlib import Path

import modelopt
import onnx
from modelopt.onnx.quantization.int8 import quantize
from modelopt.onnx.quantization.qdq_utils import qdq_to_dq
from onnxruntime.quantization import CalibrationDataReader

from tools.custom_bev.quantization.common import INDEX, feed, load, save


class Samples(CalibrationDataReader):
    def __init__(self, root, meta):
        self.directory = root / 'calib'
        self.meta = meta
        self.records = load(self.directory / 'manifest.json')
        self.seen = set()
        self.rewind()

    def __len__(self):
        return len(self.records)

    def rewind(self):
        self.pos = 0

    def get_first(self):
        return feed(self.directory, 0, self.meta)

    def get_next(self):
        if self.pos == len(self):
            return None
        batch = feed(self.directory, self.pos, self.meta)
        self.seen.add(self.pos)
        self.pos += 1
        if self.pos % 8 == 0:
            print('ModelOpt calibration', self.pos, '/', len(self))
        return batch


def run(root, task):
    src = root / 'fp32' / task
    out = root / 'int8_qdq' / task
    out.mkdir(parents=True, exist_ok=True)
    meta = load(src / 'model.json')
    selected = set(load(root / 'policy.json')['quantize'])
    reader = Samples(root, meta)
    # ModelOpt can write intermediate ONNX files alongside its input.
    with tempfile.TemporaryDirectory(dir=str(out)) as folder:
        tmp = Path(folder) / 'base.onnx'
        shutil.copyfile(src / 'model.onnx', tmp)
        quantized = quantize(
            onnx_path=str(tmp),
            calibration_method='max',
            calibration_data_reader=reader,
            calibration_eps=['cpu'],
            op_types_to_quantize=['Conv'],
            nodes_to_quantize=['^' + re.escape(name) + '$' for name in sorted(selected)],
            nodes_to_exclude=[],
            op_types_to_exclude=[],
            high_precision_dtype='fp32',
            passes=[],
            enable_gemv_detection_for_trt=False,
            intermediate_generated_files=[],
        )
        if not selected or not reader.seen or len(reader.seen) != len(reader):
            raise ValueError('Missing calibration frames')
        quantized = qdq_to_dq(quantized)
    original = onnx.load(str(src / 'model.onnx'))
    # Keep portable ScatterND function as well as the native TensorRT plugin node.
    quantized.ir_version = original.ir_version
    for key in ('functions', 'opset_import'):
        field = getattr(quantized, key)
        del field[:]
        field.extend(getattr(original, key))
    graph = quantized.graph
    ops = collections.Counter(n.op_type for n in graph.node)
    producers = {o: n for n in graph.node for o in n.output}
    used = {
        n.name
        for n in graph.node
        if n.op_type == 'Conv'
        and n.input[1] in producers
        and producers[n.input[1]].op_type == 'DequantizeLinear'
    }
    if selected != used or not ops['QuantizeLinear'] or ops['bev_pool_v2'] != 1:
        raise ValueError('Q/DQ coverage differs from policy: ' + str(selected ^ used))
    if [x.name for x in graph.output] != meta['output_names'] or [x.name for x in graph.input] != [
        'img',
        *INDEX,
    ]:
        raise ValueError('Changed graph interface')
    for x in graph.input[1:]:
        tensor = x.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.INT32 or tensor.shape.dim[0].HasField('dim_value'):
            raise ValueError('Lost dynamic INT32 input ' + x.name)
    onnx.checker.check_model(quantized)
    onnx.save(quantized, str(out / 'model.onnx'))
    save(
        out / 'calibration.json',
        dict(
            version=modelopt.__version__, method='max', nodes=sorted(used), frames=len(reader), ops=ops
        ),
    )
    print(
        'ModelOpt',
        modelopt.__version__,
        'INT8 Conv',
        len(used),
        'Q/DQ',
        ops['QuantizeLinear'],
        ops['DequantizeLinear'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('task', choices=['det', 'occ'])
    args = parser.parse_args()
    run(args.out, args.task)
