"""CUDA device selection from the process environment, without importing torch."""
import os


def visible_devices():
    value = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not value or value == '-1':
        return []
    devices = [part.strip() for part in value.split(',')]
    if not all(devices) or '-1' in devices or len(set(devices)) != len(devices):
        raise ValueError('CUDA_VISIBLE_DEVICES must contain distinct, nonempty GPU IDs')
    return devices


def validate_cuda(torch):
    requested = visible_devices()
    if requested and (not torch.cuda.is_available() or torch.cuda.device_count() != len(requested)):
        raise ValueError('Requested GPUs are not all visible; check CUDA_VISIBLE_DEVICES and CUDA availability')
