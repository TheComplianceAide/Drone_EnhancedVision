"""Core ML without coremltools in between, for the nets while they run.

coremltools gives Core ML single precision, copies every answer, and keeps
Python's lock as long as the net runs, so that nothing else moves meanwhile.
Here both sides use the same half-precision memory (an IOSurface), which is
what the Neural Engine reads, and PyObjC lets go of the lock.
"""
import ctypes
import math

import numpy as np
import torch

UNITS = {'CPU_ONLY': 'MLComputeUnitsCPUOnly', 'CPU_AND_GPU': 'MLComputeUnitsCPUAndGPU', 'CPU_AND_NE': 'MLComputeUnitsCPUAndNeuralEngine'}


class Shared:
    """Half-precision numbers that Core ML and the processor both see."""

    def __init__(self, shape):
        import CoreML
        import objc
        import Quartz
        self.q, self.shape, rows = Quartz, tuple(shape), math.prod(shape[:-1])
        code, self.pixels = Quartz.CVPixelBufferCreate(None, shape[-1], rows, Quartz.kCVPixelFormatType_OneComponent16Half,
                                                       {Quartz.kCVPixelBufferIOSurfacePropertiesKey: {}}, None)
        if code or self.pixels is None:
            raise RuntimeError(f'no shared memory: {code}')
        self.array = CoreML.MLMultiArray.alloc().initWithPixelBuffer_shape_(self.pixels, list(self.shape))
        if self.array is None:
            raise RuntimeError('Core ML does not take the shared memory')
        self.row = Quartz.CVPixelBufferGetBytesPerRow(self.pixels)      # may be longer than the numbers in it
        self.bytes, self.id = self.row * rows, objc.pyobjc_id(self.pixels)
        self.where = ctypes.CDLL('/System/Library/Frameworks/CoreVideo.framework/CoreVideo').CVPixelBufferGetBaseAddress
        self.where.restype, self.where.argtypes = ctypes.c_void_p, [ctypes.c_void_p]

    def open(self, use):
        """``use(tensor over the memory)``, while nobody else may write there."""
        self.q.CVPixelBufferLockBaseAddress(self.pixels, 0)
        try:
            steps = [2, self.row]
            for n in self.shape[-2:0:-1]:
                steps.append(steps[-1] * n)
            memory = (ctypes.c_char * self.bytes).from_address(self.where(self.id))
            return use(torch.from_numpy(np.ndarray(self.shape, np.float16, memory, strides=steps[::-1])))
        finally:
            self.q.CVPixelBufferUnlockBaseAddress(self.pixels, 0)


class Direct:
    def __init__(self, compiled, unit, inputs, outputs):
        """``inputs`` and ``outputs``: name -> shape."""
        import CoreML
        from Foundation import NSURL
        self.c, how = CoreML, CoreML.MLModelConfiguration.alloc().init()
        how.setComputeUnits_(getattr(CoreML, UNITS[unit]))
        self.model, wrong = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(NSURL.fileURLWithPath_(str(compiled)), how, None)
        if self.model is None:
            raise RuntimeError(str(wrong))
        self.inputs, self.outputs = ({n: Shared(s) for n, s in d.items()} for d in (inputs, outputs))
        given = {n: CoreML.MLFeatureValue.featureValueWithMultiArray_(m.array) for n, m in self.inputs.items()}
        self.given, wrong = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_(given, None)
        if self.given is None:
            raise RuntimeError(str(wrong))
        self.options = CoreML.MLPredictionOptions.alloc().init()
        self.options.setOutputBackings_({n: m.array for n, m in self.outputs.items()})

    def run(self, x, device, here=(), half=False, meanwhile=None):
        """The answers on ``device``; those named in ``here`` as numbers of the processor, which waits for nobody.
        ``half``: as they are, in half precision, which is there sooner.  ``meanwhile``: hands the GPU some work of its
        own, which it does while the Neural Engine is at this."""
        for memory, v in zip(self.inputs.values(), x):
            v = v.detach().to(torch.float16)
            memory.open(lambda there: there.copy_(v))   # the GPU writes there itself
        if meanwhile is not None:
            meanwhile()
        got, wrong = self.model.predictionFromFeatures_options_error_(self.given, self.options, None)
        if got is None:
            raise RuntimeError(str(wrong))
        return [memory.open((lambda there: there.float().numpy()) if n in here else (lambda there: there.to(device, None if half else torch.float32, copy=True)))
                for n, memory in self.outputs.items()]
