"""Weight-only symmetric PTQ; INT16/INT8/INT4, FP32 biases/activations."""
import copy
import itertools
from pathlib import Path
import numpy as np
import torch
from torch import nn

BITS = (32, 16, 8, 4)


def allocations():
    return list(itertools.product(BITS, repeat=3))


def quantize_weight(weight, bits):
    if bits not in BITS:
        raise ValueError(bits)
    if bits == 32:
        return weight.clone(), None, None
    qmax = 2**(bits-1)-1
    maximum = weight.abs().max().item()
    scale = maximum/qmax if maximum else 1.
    q = torch.clamp(torch.round(weight/scale), -qmax, qmax)
    return q*scale, q, scale


def quantize(model, bits):
    if len(bits) != 3:
        raise ValueError("Three layer precisions required")
    # Always clone the original reference; callers must pass the FP32 model.
    result = copy.deepcopy(model)
    for layer, b in zip((m for m in result if isinstance(m, nn.Linear)), bits):
        value, _, _ = quantize_weight(layer.weight.detach(), b)
        with torch.no_grad():
            layer.weight.copy_(value)
    return result.eval()


def storage(model, bits, path=None):
    """Pack real integers for storage; this does NOT provide low-bit execution.
    Payload includes FP32 biases and one FP32 scale per quantized layer.
    NPZ container overhead is measured separately from the packed payload.
    """
    arrays, weight_bytes, extra_bytes = {}, 0, 0
    for i, (layer, b) in enumerate(zip((m for m in model if isinstance(m, nn.Linear)), bits)):
        w = layer.weight.detach()
        _, q, scale = quantize_weight(w, b)
        if b == 32:
            a = w.cpu().numpy().astype(np.float32)
        elif b in (16, 8):
            a = q.cpu().numpy().astype(np.int16 if b == 16 else np.int8)
        else:
            nibble = (q.cpu().numpy().ravel().astype(np.int8) & 15).astype(np.uint8)
            if len(nibble) % 2:
                nibble = np.pad(nibble, (0, 1))
            a = nibble[::2] | (nibble[1::2] << 4)
        arrays[f"w{i}"] = a; weight_bytes += a.nbytes
        arrays[f"b{i}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
        extra_bytes += arrays[f"b{i}"].nbytes
        if scale is not None:
            arrays[f"scale{i}"] = np.array(scale, dtype=np.float32); extra_bytes += 4
    arrays["bits"] = np.array(bits, dtype=np.int8)
    arrays["shapes"] = np.array([list(m.weight.shape) for m in model if isinstance(m, nn.Linear)], dtype=np.int32)
    metadata_bytes = arrays["bits"].nbytes + arrays["shapes"].nbytes
    file_bytes = None
    if path is not None:
        np.savez(path, **arrays)
        file_bytes = Path(path).stat().st_size
    return {"weight_payload_bytes": weight_bytes, "bias_and_scale_bytes": extra_bytes,
            "metadata_bytes": metadata_bytes,
            "packed_payload_bytes": weight_bytes+extra_bytes+metadata_bytes, "npz_file_bytes": file_bytes,
            "execution": "fake quantization: FP32 dequantized weights; no memory/speed claim"}


def load_packed(path):
    from .network import ValueNetwork
    data = np.load(path)
    model = ValueNetwork(int(data["shapes"][0, 1]))
    for i, (layer, b) in enumerate(zip((m for m in model if isinstance(m, nn.Linear)), data["bits"])):
        w = data[f"w{i}"]
        if b == 4:
            nibble = np.stack([w & 15, w >> 4], axis=1).ravel().astype(np.int8)
            q = np.where(nibble >= 8, nibble-16, nibble)
            w = q[:int(np.prod(data["shapes"][i]))].reshape(data["shapes"][i])
        w = w.astype(np.float32)
        if b != 32:
            w *= data[f"scale{i}"]
        with torch.no_grad():
            layer.weight.copy_(torch.from_numpy(w))
            layer.bias.copy_(torch.from_numpy(data[f"b{i}"]))
    return model.eval()
