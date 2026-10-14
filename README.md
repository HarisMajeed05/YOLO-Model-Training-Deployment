# YOLO Model Training and Deployment

Train a custom YOLO11 object detector and run it on images, video or a webcam. The examples use the Coin Detection dataset (penny, nickel, dime, quarter) and the Candy Brands dataset, and the same steps work for any labeled dataset.

It runs on CPU by default. Add `--gpu` to use a GPU. If no GPU is found it falls back to CPU.

## What it adds to a plain `yolo detect train`

- One environment and one flag for CPU or GPU
- Numbered checkpoints during training (`--checkpoint-interval`), so a crash does not lose the whole run
- Ctrl+C safe. Stopping early prints the command to continue from the last completed epoch.

## Datasets

- Coin dataset: https://s3.us-west-1.amazonaws.com/evanjuras.com/resources/YOLO_coin_data_12DEC30.zip
- Candy dataset: https://www.kaggle.com/datasets/ruopengan/candy-brands-for-object-detection

## Project structure

```
scripts/
  train_val_split.py   split a labeled dataset into train and val
  train.py             training with CPU/GPU switch and checkpoints
  detect.py            run on image, folder, video or webcam
  test_folder_to_video.py
convert_to_yolo.py     convert the Candy dataset CSV labels to YOLO format
data_coin.yaml         dataset config for the coin dataset
data_candy.yaml        dataset config for the candy dataset
environment.yml
requirements.txt
```

## 1. Setup

```bash
conda env create -f environment.yml
conda activate yolo11-env
```

This installs the CPU build of PyTorch. To use a GPU later, upgrade in place:

```bash
pip install --upgrade torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

Check [pytorch.org](https://pytorch.org/get-started/locally) for the right command if you use a different CUDA version. To check that the GPU is detected:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Prepare the dataset

For the coin dataset (or any dataset with `images/` and `labels/` folders):

```bash
python scripts/train_val_split.py --datapath "C:\path\to\coin_dataset" --train-pct 0.8
```

This creates `data/train` and `data/val`, each with `images/` and `labels/`.

For the candy dataset, first run `convert_to_yolo.py` to turn the Kaggle CSV annotations into YOLO labels, then run `train_val_split.py`.

Open `data_coin.yaml` (or `data_candy.yaml`) and set `path:` to the absolute path of your data folder. If you use another dataset, change `nc` and `names` to match your classes.

## 3. Train

```bash
# CPU
python scripts/train.py --data data_coin.yaml --model yolo11s.pt --epochs 60

# GPU
python scripts/train.py --data data_coin.yaml --model yolo11s.pt --epochs 60 --gpu
```

To stop, press Ctrl+C. The script prints the exact resume command, which looks like this:

```bash
python scripts/train.py --data data_coin.yaml --resume --project runs/detect --name train --epochs 60
```

Checkpoints:

- `last.pt` and `best.pt` are saved by Ultralytics after every epoch and are never deleted.
- The script also saves numbered snapshots such as `epoch5.pt` and `epoch10.pt` every 5 epochs by default.
- Only the latest 3 snapshots are kept (`--keep-checkpoints`).
- If you press Ctrl+C, the unfinished epoch is lost. Training resumes from the end of the last completed epoch.

On CPU, training is much slower than on GPU. For the coin dataset (750 images), try `yolo11n.pt` first to see how long it takes.

## 4. Run the trained model

```bash
# Webcam
python scripts/detect.py --model runs/detect/train/weights/best.pt --source usb0

# Image
python scripts/detect.py --model runs/detect/train/weights/best.pt --source path/to/image.jpg

# Folder of images
python scripts/detect.py --model runs/detect/train/weights/best.pt --source data/val/images/

# Video
python scripts/detect.py --model runs/detect/train/weights/best.pt --source test_vid.mp4

# GPU
python scripts/detect.py --model runs/detect/train/weights/best.pt --source usb0 --gpu
```

Press `q` to quit. The overlay shows FPS, the object count, and the class name and confidence on each box.

## Troubleshooting

**Training looks stuck on CPU.** CPU training is slow. If epoch lines are still printing, it is working. Lower `--imgsz` to 480 or use `yolo11n.pt` to speed it up.

**`--resume` says no checkpoint was found.** `--project` and `--name` must match the original run. The defaults are `runs/detect` and `train`.

**mAP50 stays below 0.60.** Check the dataset first for wrong boxes, missing labels or inconsistent classes.

## Credit

The structure and workflow are adapted from Evan Juras (EJ Technology Consultants), "How to Train YOLO11 Object Detection Models Locally with NVIDIA". This version adds CPU defaults, checkpointing and Ctrl+C safe resume.
