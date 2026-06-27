# Dataset Placeholder

The original data archives were present on the remote instance as:

- `/root/autodl-tmp/ei_glass_seg/data/train.zip` (~12 GB)
- `/root/autodl-tmp/ei_glass_seg/data/test.zip` (~4.7 GB)

They are intentionally excluded from this reproducibility package and should
not be committed to GitHub.

To rerun experiments, place the archives here:

```text
data/train.zip
data/test.zip
```

Then run:

```bash
python src/check_zip_dataset.py
```

