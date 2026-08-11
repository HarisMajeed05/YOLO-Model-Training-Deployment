# YOLO Model Tutorial, Training and Deployment

Train a custom YOLO11 object detection model and deploy it on an image,
video, or webcam feed. Built around the Coin Detection Dataset (penny,
nickel, dime, quarter), works the same for any other labeled dataset.

Runs on CPU by default, no GPU required. A single `--gpu` flag switches to
GPU training or inference when one is available, with a clean fallback to
CPU if it isn't.

## What makes this different from a bare `yolo detect train` command

- **CPU by default, GPU on request.** No separate CPU/GPU setup paths to
  maintain, one environment, one flag.
- **Crash resistant checkpointing.** Saves numbered checkpoints periodically
  during training (`--checkpoint-interval`), not just at the very end, so a
  crash or power loss partway through a long run doesn't cost you the whole
  thing.
- **Safe to stop with Ctrl+C, and resume exactly where you left off.**
  Stopping training early prints the exact command to continue from the last
  completed epoch, same optimizer state, not starting over.

## Dataset Used

**Candy Dataset:** https://www.kaggle.com/datasets/ruopengan/candy-brands-for-object-detection

**Coin Dataset:** https://s3.us-west-1.amazonaws.com/evanjuras.com/resources/YOLO_coin_data_12DEC30.zip

## Project structure

```
yolo-tutorial/
├── scripts/
│   ├── train_val_split.py   splits a labeled dataset into train/val folders
│   ├── train.py               training, with CPU/GPU toggle and checkpointing
│   └── detect.py               inference: image, folder, video, or webcam
├── data.yaml          dataset config template, pre-filled for coins
├── environment.yml
├── requirements.txt
└── .gitignore
```

## 1. Setup

```bash
conda env create -f environment.yml
conda activate yolo11-env
```

This installs the CPU build of PyTorch by default, which is what you want
given no GPU is available right now.

**If you get a GPU later**, upgrade the same environment in place, no need
to recreate it:

```bash
conda activate yolo11-env
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Check the PyTorch install page (pytorch.org/get-started/locally) for the
current command if you're on a newer CUDA version.

Verify GPU is actually detected once installed:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU found')"
```

## 2. Prepare the dataset

Using the Coin Detection Dataset (or any dataset with the same `images/` +
`labels/` layout):

```bash
python scripts/train_val_split.py --datapath "C:\path\to\coin_dataset" --train-pct 0.8
```

This creates:

```
data/
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

Then copy `data.yaml.example` to `data.yaml` in the project root and update
the `path:` line to point at your `data/` folder's absolute path. It's
already filled in with the four coin classes (penny, nickel, dime, quarter),
matching the order in the Coin Detection Dataset's `classes.txt`. If you use
a different dataset, update `nc` and `names` to match.

## 3. Train

**CPU (default), fresh run:**

```bash
python scripts/train.py --data data.yaml --model yolo11s.pt --epochs 60
```

**GPU, fresh run:**

```bash
python scripts/train.py --data data.yaml --model yolo11s.pt --epochs 60 --gpu
```

If `--gpu` is given but no CUDA-capable GPU is found, it prints a warning
and trains on CPU instead rather than crashing, so the exact same command
works on either machine.

**Stop early any time with Ctrl+C.** The script prints the exact resume
command before exiting:

```bash
python scripts/train.py --data data.yaml --resume --project runs/detect --name train --epochs 60
```

**Checkpoint behavior, worth understanding precisely:** `last.pt` and
`best.pt` are saved automatically at the end of every epoch by Ultralytics
itself, these are never deleted. On top of that, this script also saves
numbered snapshots (`epoch5.pt`, `epoch10.pt`, etc, controlled by
`--checkpoint-interval`, default every 5 epochs) as extra crash insurance.
Only the most recent `--keep-checkpoints` of these (default 3) are kept,
older ones are deleted automatically as new ones are saved, so a long
training run doesn't quietly fill up your disk with dozens of snapshots you
don't need. If you press Ctrl+C, the partial epoch in progress is not saved,
only fully completed epochs are, since there's no safe way to checkpoint
mid-batch without corrupting the optimizer state. Training resumes from the
end of the last complete epoch, not from the exact instant you pressed
Ctrl+C.

On CPU, training is genuinely slow, expect roughly 10 to 30x longer per
epoch than an equivalent GPU run depending on your CPU and image count. For
the Coin Detection Dataset specifically (750 images), start with
`yolo11n.pt` (the smallest model) on CPU to get a feel for timing before
committing to a longer run.

## 4. Run the trained model

```bash
# Webcam
python scripts/detect.py --model runs/detect/train/weights/best.pt --source usb0

# Image
python scripts/detect.py --model runs/detect/train/weights/best.pt --source "C:\Users\haris\OneDrive\Desktop\Projects\YOLO-Model-Training-Deployment\data\val\images\IMG_3390.JPG.jpg"

# Folder of images
python scripts/detect.py --model runs/detect/train/weights/best.pt --source data/val/images/

# Video file
python scripts/detect.py --model runs/detect/train/weights/best.pt --source test_vid.mp4

# GPU inference
python scripts/detect.py --model runs/detect/train/weights/best.pt --source usb0 --gpu
```

Press `q` to quit. The overlay shows FPS, object count, and a label with
class name and confidence on every detected box, matching the reference
article's output.

## Troubleshooting

**Training seems stuck or extremely slow on CPU**: this is expected, not
broken. Check the terminal is actually printing epoch progress lines, if it
is, it's working, just slow. Lower `--imgsz` to 480 or use `yolo11n.pt`
instead of `yolo11s.pt` to speed it up.

**`--resume` says no checkpoint found**: `--project` and `--name` must
match the run you're trying to resume exactly, they default to
`runs/detect` and `train`, but if you customized them on the original run,
pass the same values when resuming.

**mAP50 stays below 0.60 after training**: usually means something is wrong
with the dataset itself, mislabeled boxes, missing labels, or inconsistent
class assignment, rather than a training parameter problem. Review a sample
of your labeled images before training longer.

## Credit

Structure and workflow adapted from Evan Juras / EJ Technology Consultants'
"How to Train YOLO11 Object Detection Models Locally with NVIDIA" guide,
with CPU-first defaults, checkpointing, and Ctrl+C safe resume added on top.
