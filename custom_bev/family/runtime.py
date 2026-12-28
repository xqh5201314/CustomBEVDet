"""Run trusted TensorRT 10 plans with the SDK plugins and PyTorch-owned I/O."""
import ctypes
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import torch


def _tensorrt():
    try:
        import tensorrt as trt
    except ModuleNotFoundError as exc:
        if exc.name != 'tensorrt':
            raise
        # NVIDIA's tarball ships a matching Python wheel. Load its native
        # extension from a temporary directory without installing into conda.
        root = os.getenv('TENSORRT_ROOT') or os.getenv('TRT_ROOT')
        abi = f'cp{sys.version_info.major}{sys.version_info.minor}'
        pattern = f'tensorrt-10.*-{abi}-*.whl'
        wheels = sorted((Path(root) / 'python').glob(pattern)) if root else []
        if len(wheels) != 1:
            raise RuntimeError(f'Install TensorRT 10 or set TENSORRT_ROOT with one '
                               f'python/{pattern} and its lib directory on LD_LIBRARY_PATH') from exc
        with tempfile.TemporaryDirectory() as folder, zipfile.ZipFile(wheels[0]) as wheel:
            wheel.extractall(folder)
            sys.path.insert(0, folder)
            try:
                import tensorrt as trt
            finally:
                sys.path.remove(folder)
    if not trt.__version__.startswith('10.'):
        raise RuntimeError(f'Expected TensorRT 10, found {trt.__version__}')
    return trt


class Runner:
    """Synchronous inference for one frame per call, with explicit history tensors."""

    def __init__(self, sdk, engine_path, device):
        device = torch.device(device)
        if device.type != 'cuda':
            raise ValueError('TensorRT requires a CUDA device')
        trt = _tensorrt()
        self.logger = trt.Logger(trt.Logger.WARNING)
        if not trt.init_libnvinfer_plugins(self.logger, ''):
            raise RuntimeError('Cannot register the built-in TensorRT plugins')
        library = Path(sdk) / 'build/libtrt_bev_occ.so'
        self.plugins = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_GLOBAL)
        with torch.cuda.device(device):
            self.device = torch.device('cuda', torch.cuda.current_device())
            self.stream = torch.cuda.Stream(device=self.device)
            self.runtime = trt.Runtime(self.logger)
            self.engine = self.runtime.deserialize_cuda_engine(Path(engine_path).read_bytes())
            if self.engine is None:
                raise RuntimeError(f'Cannot load {engine_path} with {library} and TensorRT '
                                   f'{trt.__version__}. Check the plan version and GPU architecture.')
            self.context = self.engine.create_execution_context()
            if self.context is None:
                raise RuntimeError(f'Cannot create execution context for {engine_path}')

        engine = self.engine
        dtypes = {trt.float16: torch.float16, trt.float32: torch.float32,
                  trt.int32: torch.int32, trt.int64: torch.int64, trt.int8: torch.int8}
        self.inputs, self.outputs = {}, {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            if (engine.get_tensor_location(name) != trt.TensorLocation.DEVICE or
                    engine.get_tensor_format(name) != trt.TensorFormat.LINEAR):
                raise ValueError(f'{name} requires a linear GPU binding')
            dtype = dtypes[engine.get_tensor_dtype(name)]
            if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                shape = tuple(engine.get_tensor_shape(name))
                if -1 in shape:
                    lo, _, hi = engine.get_tensor_profile_shape(name, 0)
                    self.inputs[name] = (dtype, tuple(lo), tuple(hi))
                else:
                    self.inputs[name] = (dtype, shape, shape)
            else:
                self.outputs[name] = dtype

    @torch.no_grad()
    def __call__(self, inputs):
        if inputs.keys() != self.inputs.keys():
            raise ValueError(f'Engine input mismatch. Missing {self.inputs.keys() - inputs.keys()}, '
                             f'unexpected {inputs.keys() - self.inputs.keys()}')
        context = self.context
        with torch.cuda.device(self.device):
            buffers, result = {}, {}
            # Manifest shapes are the opt point. The five rank and interval
            # vectors must use the actual calibration-specific lengths.
            for name, (dtype, lo, hi) in self.inputs.items():
                shape = tuple(inputs[name].shape)
                if (len(shape) != len(lo) or any(not a <= s <= b for a, s, b in zip(lo, shape, hi))
                        or not context.set_input_shape(name, shape)):
                    raise ValueError(f'{name} shape {shape} outside engine profile {lo} to {hi}')
                buffers[name] = inputs[name].to(device=self.device, dtype=dtype).contiguous()
            missing = context.infer_shapes()
            if missing:
                raise RuntimeError(f'Incomplete TensorRT shapes for {missing}')
            for name, dtype in self.outputs.items():
                shape = tuple(context.get_tensor_shape(name))
                if -1 in shape:
                    raise RuntimeError(f'Unresolved output shape for {name}: {shape}')
                result[name] = torch.empty(shape, device=self.device, dtype=dtype)
            for name, tensor in {**buffers, **result}.items():
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f'Cannot bind {name}')
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            if not context.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError('TensorRT execution failed')
            self.stream.synchronize()
            return result
