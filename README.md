# Real-Time Object Detection for an AI Attendance System

A small end-to-end computer-vision pipeline: capture frames from a webcam, label them, train a YOLO11n model, and run the trained model live on a webcam feed. This was the detection part of a graduation project for an AI-based attendance system.

## What it does

The project detects six object classes in a live camera feed: `Phone`, `black`, `box`, `faces`, `note`, `tissue`. The trained model runs frame by frame and draws boxes and labels on everything it finds, and you can save an annotated frame with a keypress.

## Pipeline

1. **Capture frames** - `video_capture.py` opens the default webcam with OpenCV. Press `S` to save the current frame as a PNG into the output folder, `Esc` to quit.
2. **Label** - the saved frames were uploaded to Roboflow, annotated there, and exported as a YOLO dataset with a 70/20/10 train / validation / test split.
3. **Train** - `training_module.py` fine-tunes YOLO11n (`yolo11n.pt`) for 50 epochs with batch size 8 and image size 640.
4. **Detect** - `real_time_module.py` loads the trained weights and runs detection on the live webcam feed, drawing the result. `S` saves the annotated frame, `Esc` quits.

## Files

| File | Purpose |
| --- | --- |
| `video_capture.py` | Capture and save webcam frames for labelling |
| `training_module.py` | Train YOLO11n on the labelled dataset |
| `real_time_module.py` | Run the trained model on a live webcam feed |
| `data.yaml` | Dataset definition used by Ultralytics (paths, 6 classes, Roboflow source) |

## Dataset

`data.yaml` points at a public Roboflow dataset:

- Workspace: `mohamed-madkour`
- Project: `ai-attendence-yvyrs`, version 1
- URL: https://universe.roboflow.com/mohamed-madkour/ai-attendence-yvyrs/dataset/1
- Licence: CC BY 4.0

The dataset images and the trained `.pt` weight files are **not** in this repository. The captured frames show people, so they are not published here. Download the dataset from the Roboflow link above, which also carries the licence terms for the images.

## How to run

Requirements: Python 3 with `opencv-python`, `ultralytics` and `numpy`.

```
pip install opencv-python ultralytics numpy
```

1. Run `video_capture.py`, press `S` to save frames, `Esc` when you have enough.
2. Upload the frames to Roboflow, label them, and export the dataset in YOLO format with the 70/20/10 split. Download it so that `data.yaml` sits in the dataset root.
3. Set `data_path` in `training_module.py` to your `data.yaml`, then run `training_module.py`. Weights are written to `<save_dir>/custom_yolo_training/weights/best.pt`.
4. Point the model path in `real_time_module.py` at that `best.pt`, then run `real_time_module.py`.

## Paths to change

The scripts were written on Windows and use fixed absolute paths. Change these variables before running:

- `video_capture.py` - `output_dir` (folder where captured frames are saved)
- `training_module.py` - the `YOLO(...)` path to `yolo11n.pt`, `data_path`, `save_dir`
- `real_time_module.py` - the `YOLO(...)` path to `best.pt`, `output_dir`

The code is left exactly as originally written.

## Note

The original run instructions for this project were written in Arabic. This README is the English version of them.
