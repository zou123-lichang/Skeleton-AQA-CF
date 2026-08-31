# Environment freeze note

- `environment_fms_cf.yml` records the explicit packages requested in the Conda environment history.
- `environment_fms_cf_requirements.txt` records the resolved Conda packages in requirements form.
- A pure `explicit` export was not available because the existing environment contains external packages that Conda cannot represent in that format.
- `environment_gpu_smoke.json` records the interpreter, PyTorch/CUDA build, GPU identity, and smoke-test result used for the sensitivity experiments.
