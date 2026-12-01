"""Compatibility entry point for measured head benchmarks.

Exports are deliberately separate: this command never overwrites models.
For full audio pipeline timings use benchmark_full_pipeline.py.
"""
from benchmark_final_models import main

if __name__ == '__main__':
    main()
