# YOLOv5s Fine-Tuning Guide

This directory contains a cloned copy of the official Ultralytics YOLOv5 repository under `yolov5/` plus this guide for fine-tuning the small model (`yolov5s`).

## 1. Environment Setup

Recommended: create an isolated Python environment (venv or Conda).

### PowerShell (venv)
```powershell
Set-Location -Path 'd:\TEL_CV\target_recognition\yolov5s'
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r yolov5\requirements.txt
```

(Optional) If CUDA is available, ensure the correct torch build:
```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Verify:
```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## 2. Dataset Preparation (YOLO Format)
Organize your custom dataset in YOLO format:
```
DATA_ROOT/
  images/
    train/  *.jpg|*.png
    val/    *.jpg|*.png
  labels/
    train/  *.txt (one per image)
    val/    *.txt
```
Each label file line: `class x_center y_center width height` (all normalized 0-1 relative to image size).

Create a `data.yaml` (place inside `yolov5/` or alongside this README). Example for 3 classes:
```yaml
# data.yaml
train: d:/TEL_CV/datasets/mydata/images/train
val: d:/TEL_CV/datasets/mydata/images/val
# Optional test: d:/TEL_CV/datasets/mydata/images/test

nc: 3
names: ["class_a", "class_b", "class_c"]
```
Adjust paths to your actual dataset root. Use forward slashes or escaped backslashes.

## 3. Starting a Fine-Tune (Transfer Learning)
From the cloned repo directory:
```powershell
Set-Location -Path 'd:\TEL_CV\target_recognition\yolov5s\yolov5'
python train.py --img 640 --batch 16 --epochs 100 --data ../data.yaml --weights yolov5s.pt --project ../runs_train --name custom_yolov5s --cache
```
Key flags:
- `--weights yolov5s.pt`: start from pretrained small model.
- `--img 640`: image size (match to dataset + constraints).
- `--batch 16`: adjust to GPU memory.
- `--epochs 100`: increase/decrease based on convergence.
- `--cache`: (optional) cache images for speed.

## 4. Freezing Layers (Partial Fine-Tune)
To freeze backbone layers and only train heads:
```powershell
python train.py --img 640 --batch 16 --epochs 100 --data ../data.yaml --weights yolov5s.pt --freeze 10 --project ../runs_train --name ft_freeze
```
`--freeze n` freezes first `n` layers (see printed model summary for layer indices).

## 5. Hyperparameter Tweaks
Use built-in hyp files: `data/hyps/hyp.scratch-low.yaml` or others:
```powershell
python train.py --img 640 --batch 16 --epochs 150 --data ../data.yaml --weights yolov5s.pt --hyp data/hyps/hyp.scratch-low.yaml
```
Adjust LR, momentum, augmentations inside the hyp YAML for experimentation.

## 6. Resuming / Continuing Training
If interrupted:
```powershell
python train.py --resume runs/train/custom_yolov5s/weights/last.pt
```
Or resume with modified epochs: copy last weights path and re-run with desired flags.

## 7. Evaluation
After training finishes, YOLOv5 automatically evaluates on validation set. To manually run validation later:
```powershell
python val.py --data ../data.yaml --weights runs/train/custom_yolov5s/weights/best.pt --img 640
```

## 8. Inference (Prediction)
Single image:
```powershell
python detect.py --weights runs/train/custom_yolov5s/weights/best.pt --img 640 --source path/to/image.jpg --conf 0.25
```
Folder/Webcam:
```powershell
python detect.py --weights runs/train/custom_yolov5s/weights/best.pt --img 640 --source path/to/images_folder
python detect.py --weights runs/train/custom_yolov5s/weights/best.pt --source 0  # webcam
```
Results saved to `runs/detect/...`.

## 9. Exporting Model
Export to ONNX or TorchScript:
```powershell
python export.py --weights runs/train/custom_yolov5s/weights/best.pt --include onnx torchscript
```
Locate exported file in `yolov5/` root or `runs/train/...` depending on version.

## 10. Tips & Troubleshooting
- Check class counts: mismatch between `nc` and labels causes errors.
- Empty or missing label files: ensure every training image has a `.txt` (can be empty if no objects).
- Memory issues: reduce `--batch`, lower `--img`, or use `--rect`.
- Slow CPU loading: add `--workers 0` (on Windows if dataloader issues occur).

## 11. Minimal Script Example
You can reference `main.py` (currently empty) to wrap a training call:
```python
# yolov5s/main.py
import subprocess, pathlib
repo = pathlib.Path(__file__).parent / "yolov5"
cmd = ["python", "train.py", "--img", "640", "--batch", "16", "--epochs", "50", "--data", "../data.yaml", "--weights", "yolov5s.pt"]
subprocess.run(cmd, cwd=repo)
```
Run:
```powershell
python main.py
```

## 12. Next Steps
- Populate `data.yaml` with real paths.
- Add dataset and verify label integrity.
- Start base training; then iterate with hyperparameters.

Refer to official repo docs in `yolov5/README.md` for advanced features (AutoAnchor, pruning, augmentation details).
