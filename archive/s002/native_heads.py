"""Own fitted native/Ordered conditional heads and their canonical saved inference."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from power_core import IRON, coupling, features


def _inventory(arrays):
    return {name: {'dtype': str(value.dtype), 'shape': list(value.shape),
                   'sha256': hashlib.sha256(value.tobytes()).hexdigest()}
            for name, value in sorted(arrays.items())}


def _model_arrays(model):
    """Traverse the actual fitted object, including neural parameters and transforms."""
    import torch
    seen, arrays, tensor_count = set(), {}, 0

    def visit(obj, name):
        nonlocal tensor_count
        if id(obj) in seen:
            return
        if isinstance(obj, (torch.Tensor, np.ndarray)):
            seen.add(id(obj))
            value = obj.detach().cpu().contiguous().numpy() if isinstance(obj, torch.Tensor) else obj
            if value.dtype.hasobject or not value.size:
                return
            if value.dtype.kind not in 'biufc' or not np.isfinite(value).all():
                raise ValueError('Nonfinite or unsupported fitted numeric array: ' + name)
            arrays[name] = np.array(value, copy=True, order='C')
            tensor_count += int(isinstance(obj, torch.Tensor))
            return
        if isinstance(obj, (str, bytes, int, float, bool, type(None), type,
                            pd.DataFrame, pd.Series)):
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            for key in sorted(obj, key=str):
                visit(obj[key], name + '/' + str(key))
        elif isinstance(obj, (list, tuple)):
            for index, item in enumerate(obj):
                visit(item, name + '/' + str(index))
        elif hasattr(obj, '__dict__'):
            for key, item in sorted(vars(obj).items()):
                visit(item, name + '/' + key)

    visit(model, 'model')
    if not arrays:
        raise ValueError('Fitted model has no nonempty numeric arrays')
    return arrays, tensor_count


def saved_array_fingerprints(model):
    return _inventory(_model_arrays(model)[0])

