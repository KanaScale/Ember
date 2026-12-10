"""One direct LOAD to split model materialization cost on h20."""
import os
from pathlib import Path
import sys

import runtime_weight_path_probe as probe


probe.LEASE = 'r_290e9b0996604babaf0c69b75679336e'


if __name__ == '__main__':
    os.environ.update(EMBER_WORKER_CPU_THREADS='4', EMBER_WEIGHT_CPU_THREADS='8',
                      EMBER_WEIGHT_TRANSFER_OVERLAP='1', EMBER_EARLY_CUDA_INIT='1',
                      EMBER_MODEL_META_PREWARM='1', EMBER_MODEL_STAGE_PROFILE='1')
    probe.main(Path(sys.argv[1]))
