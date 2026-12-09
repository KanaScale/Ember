"""One C16 serving comparison using the validated shared launch/cleanup path."""
from .gpu_smoke import main


if __name__ == '__main__':
    main(default_scenario='balanced_c16', purpose='serving-benchmark')
