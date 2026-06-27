# RGB-P Glass Segmentation Experiment

This lightweight experiment is designed for a quick EI-conference-style paper.

## Remote Layout

```text
/root/autodl-tmp/ei_glass_seg/
  data/
    train.zip
    test.zip
  src/
    check_zip_dataset.py
    train_zip_unet.py
  logs/
  runs/
  results/
```

## Experiments

```bash
python3 src/train_zip_unet.py --experiment rgb --epochs 30
python3 src/train_zip_unet.py --experiment rgb_p --epochs 30
python3 src/train_zip_unet.py --experiment rgb_p_edge --epochs 30
python3 src/train_zip_unet.py --experiment full --epochs 30
```

For a smoke test:

```bash
python3 src/train_zip_unet.py --experiment rgb --epochs 1 --train-limit 32 --val-limit 32 --image-size 256
```
