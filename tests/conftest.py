import os

# Provide a synthetic private HF dataset name for unit tests unless overridden.
os.environ.setdefault("LV_HF_DATASET", "example-user/secondlook-private")
