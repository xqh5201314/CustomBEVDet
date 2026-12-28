"""Validate unfused SDK ONNX files with ONNX Runtime and the PyTorch plugins.

Keep the original ONNX untouched. Each regular subgraph is an in-memory ORT
session. Host NumPy transfers at the boundaries make this a validation path.
"""
import torch

from .ops import _AlignBEVOp, _BEVPoolV2Op, _GatherBEVOp, _StereoCostVolumeOp


_PLUGINS = {
    'bev_pool_v2': (_BEVPoolV2Op.apply, ('output_height', 'output_width', 'output_z')),
    'AlignBEV': (_AlignBEVOp.apply, ()),
    'GatherBEV': (_GatherBEVOp.apply, ('curr_first',)),
    'StereoCostVolume': (_StereoCostVolumeOp.apply,
                         ('depth_start', 'depth_end', 'depth_step', 'depth_num',
                          'sid', 'bias', 'input_h', 'input_w')),
}


def _partition(graph, weights):
    """Split a topologically ordered graph and keep tensors crossing each cut."""
    groups, normal = [], []
    for node in graph.node:
        if node.op_type == 'TRT_FusedOccHead':
            raise ValueError('Validation requires the unfused ONNX without TRT_FusedOccHead')
        if node.op_type in _PLUGINS:
            if normal:
                groups.append(normal)
                normal = []
            groups.append([node])
        else:
            normal.append(node)
    if normal:
        groups.append(normal)

    # A skip connection can cross multiple plugins. A cached feature can be
    # both an input of a following node and a requested model output.
    live = {v.name for v in graph.output}
    stages = []
    for nodes in reversed(groups):
        produced = {name for node in nodes for name in node.output if name}
        consumed = {name for node in nodes for name in node.input if name} - produced
        outputs = live & produced
        if outputs:
            stages.append((nodes, consumed, outputs, live))
            live = (live - produced) | (consumed - weights.keys())
    return reversed(stages)


def _plugin(node, weights, types, device):
    import onnx

    operation, keys = _PLUGINS[node.op_type]
    attrs = {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}
    params = tuple(attrs[key] for key in keys)
    inputs, output = tuple(node.input), node.output[0]
    constants = {k: torch.from_numpy(onnx.numpy_helper.to_array(weights[k]).copy()).to(device)
                 for k in inputs if k in weights}
    types[output] = types[inputs[0]]

    def execute(values):
        args = [constants[k] if k in constants else values[k] for k in inputs]
        return {output: operation(*args, *params)}

    return execute


def _session(model, nodes, consumed, outputs, weights, types, device, providers):
    import onnx
    import onnxruntime as ort

    inputs = sorted(consumed - weights.keys())
    outputs = sorted(outputs)
    part = onnx.ModelProto()
    part.ir_version = model.ir_version
    part.opset_import.extend(model.opset_import)
    part.graph.name = 'regular_nodes'
    part.graph.node.extend(nodes)
    part.graph.initializer.extend(weights[k] for k in consumed & weights.keys())
    # Raw exports can have no intermediate value_info at all. ORT infers
    # output types, which also handles integer tensors crossing a plugin.
    for name in inputs:
        part.graph.input.append(onnx.helper.make_tensor_value_info(name, types[name], None))
    for name in outputs:
        part.graph.output.append(onnx.helper.make_empty_tensor_value_info(name))

    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, torch.get_num_threads())
    if device.type == 'cpu':
        # The six high-resolution Swin views share a process with the native
        # model. Release large attention buffers before processing the BEV.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
    session = ort.InferenceSession(part.SerializeToString(), sess_options=options,
                                   providers=providers)
    if device.type == 'cuda' and 'CUDAExecutionProvider' not in session.get_providers():
        raise RuntimeError('Requested CUDA execution requires ONNX Runtime with CUDA support')
    for arg in session.get_outputs():
        # ORT exposes ordinary tensor types as tensor(float), tensor(int64), etc.
        dtype = arg.type[len('tensor('):-1].upper()
        types[arg.name] = onnx.TensorProto.DataType.Value(dtype)

    def execute(values):
        feed = {k: values[k].detach().cpu().numpy() for k in inputs}
        arrays = session.run(outputs, feed)
        return {k: torch.from_numpy(v).to(device) for k, v in zip(outputs, arrays)}

    return execute


class Runner:
    """Compile once, then evaluate a named tensor dictionary for each frame."""

    def __init__(self, onnx_path, device):
        import onnx

        self.device = torch.device(device)
        providers = ['CPUExecutionProvider']
        if self.device.type == 'cuda':
            index = self.device.index
            if index is None:
                index = torch.cuda.current_device()
            providers.insert(0, ('CUDAExecutionProvider', {'device_id': index}))
        elif self.device.type != 'cpu':
            raise ValueError('Expected a CPU or CUDA device')

        model = onnx.load(str(onnx_path))
        graph = model.graph
        weights = {v.name: v for v in graph.initializer}
        types = {v.name: v.type.tensor_type.elem_type for v in graph.input}
        self.inputs = tuple(k for k in types if k not in weights)
        self.outputs = tuple(v.name for v in graph.output)
        types.update({k: v.data_type for k, v in weights.items()})
        self.stages = []
        for nodes, consumed, outputs, keep in _partition(graph, weights):
            if nodes[0].op_type in _PLUGINS:
                run = _plugin(nodes[0], weights, types, self.device)
            else:
                run = _session(model, nodes, consumed, outputs, weights, types,
                               self.device, providers)
            self.stages.append((run, keep))

    @torch.no_grad()
    def __call__(self, inputs):
        missing = set(self.inputs) - inputs.keys()
        if missing:
            raise ValueError(f'Missing ONNX inputs {sorted(missing)}')
        values = {k: inputs[k].to(self.device) for k in self.inputs}
        for run, keep in self.stages:
            values.update(run(values))
            values = {k: v for k, v in values.items() if k in keep}
        return {k: values[k] for k in self.outputs}
