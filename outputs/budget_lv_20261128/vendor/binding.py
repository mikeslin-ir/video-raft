import os
import subprocess

def device_env(index, uuid):
    return dict(CUDA_VISIBLE_DEVICES=str(index), CUDA_DEVICE_ORDER='PCI_BUS_ID',
                SOLVER_INPUT_GPU_UUID=uuid)


def bind_worker_device(index, uuid):
    # Parents already running can deliver the original single-UUID binding.
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible not in (uuid, str(index)) or os.environ.get('SOLVER_INPUT_GPU_UUID') != uuid:
        raise ValueError('Invalid device binding')
    inventory = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid', '--format=csv,noheader'], text=True, timeout=15)
    devices = {}
    for row in inventory.splitlines():
        number, physical_uuid = (field.strip() for field in row.split(','))
        physical_index = int(number)
        if physical_index in devices or physical_uuid in devices.values():
            raise ValueError(f'Ambiguous GPU inventory: {row}')
        devices[physical_index] = physical_uuid
    if devices.get(index) != uuid:
        raise ValueError(f'GPU {index} expected {uuid}, nvidia-smi reported {devices.get(index)}')
    os.environ.update(device_env(index, uuid))
