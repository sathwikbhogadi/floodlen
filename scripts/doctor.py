"""Report environment readiness without inventing a model input."""
import argparse
import importlib.metadata
import json
import platform
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-cuda', action='store_true')
    args = parser.parse_args()
    report = {'python': sys.version, 'executable': sys.executable,
              'platform': platform.platform(), 'nvidia_smi': shutil.which('nvidia-smi')}
    for name in ('numpy', 'torch', 'huggingface-hub', 'pytest'):
        try:
            report[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report[name] = None
    ready = False
    if report['torch']:
        import torch
        report['cuda_available'] = torch.cuda.is_available()
        report['torch_cuda'] = torch.version.cuda
        if report['cuda_available']:
            report['gpu'] = torch.cuda.get_device_name(0)
            report['vram_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
            ready = True
    print(json.dumps(report, indent=2))
    if args.require_cuda and not ready:
        raise SystemExit('CUDA-enabled PyTorch is not ready; install dependencies first.')


if __name__ == '__main__':
    main()
