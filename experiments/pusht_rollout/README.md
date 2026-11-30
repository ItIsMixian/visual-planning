# PushT rollout timing
The native epoch-eight baseline used seed 3072, history 3, frame skip 5 and batch size 128. This entry point times 200 updates at the native settings. The noise and rollout branches share the objective used by the CPU preflight. Full eight-epoch training is a separate release after measuring the budget.

Use the NYU PyTorch 2.9.1 container. The additional package versions in requirements.txt are from the baseline training environment. A private virtual environment may be needed for the full trainer. Run cpu_check.py with CUDA_VISIBLE_DEVICES empty for a data-free model-component check.

Submit timing.sbatch from the checkout root with the course Slurm account and the environment variables documented at its top. RUN_OUTPUT must be new. STABLEWM_HOME contains pusht_expert_train.h5. PREFLIGHT_DIR must contain the completed calibration and all three CPU timing receipts. TRAIN_PYTHON points to Python inside the container, and WANDB_ENTITY selects the logging destination. No account credentials, data or model weights are included.
