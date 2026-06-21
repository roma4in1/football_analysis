{\rtf1\ansi\ansicpg1252\cocoartf2870
\cocoatextscaling0\cocoaplatform0{\fonttbl\f0\fswiss\fcharset0 Helvetica;}
{\colortbl;\red255\green255\blue255;}
{\*\expandedcolortbl;;}
\paperw11900\paperh16840\margl1440\margr1440\vieww11520\viewh8400\viewkind0
\pard\tx720\tx1440\tx2160\tx2880\tx3600\tx4320\tx5040\tx5760\tx6480\tx7200\tx7920\tx8640\pardirnatural\partightenfactor0

\f0\fs24 \cf0 """\
step1_track.py \'97 pretrained YOLO + ByteTrack on a single clip.\
Goal: SEE how well off-the-shelf detection/tracking does on real footage.\
Outputs an annotated video with boxes + stable track IDs.\
"""\
import argparse\
import cv2\
import numpy as np\
from ultralytics import YOLO\
import supervision as sv\
\
# COCO class IDs we care about: 0 = person, 32 = sports ball\
PERSON_ID = 0\
BALL_ID = 32\
\
\
def main(source_path: str, output_path: str, model_name: str, conf: float):\
    # --- model ---\
    # 'yolov8n' = nano (fast, less accurate) -> try 'yolov8m' / 'yolov8x' if detection is weak.\
    # On Apple Silicon ultralytics auto-selects MPS; pass device explicitly to be safe.\
    model = YOLO(f"\{model_name\}.pt")\
\
    # --- tracker + annotators (supervision) ---\
    tracker = sv.ByteTrack()\
    box_annotator = sv.BoxAnnotator(thickness=2)\
    label_annotator = sv.LabelAnnotator(text_scale=0.5, text_thickness=1)\
\
    # --- video IO ---\
    cap = cv2.VideoCapture(source_path)\
    if not cap.isOpened():\
        raise SystemExit(f"Could not open video: \{source_path\}")\
\
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0\
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))\
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))\
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))\
\
    writer = cv2.VideoWriter(\
        output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)\
    )\
\
    frame_idx = 0\
    person_counts = []  # sanity metric: how many players detected per frame\
\
    while True:\
        ok, frame = cap.read()\
        if not ok:\
            break\
\
        # inference on this frame\
        # device="mps" for Apple Silicon; use "cpu" if MPS gives trouble, "0" for CUDA.\
        result = model(frame, conf=conf, device="mps", verbose=False)[0]\
\
        # convert ultralytics result -> supervision Detections\
        detections = sv.Detections.from_ultralytics(result)\
\
        # keep only people + ball\
        keep = np.isin(detections.class_id, [PERSON_ID, BALL_ID])\
        detections = detections[keep]\
\
        # update tracker -> assigns stable tracker_id to each detection\
        detections = tracker.update_with_detections(detections)\
\
        person_counts.append(int(np.sum(detections.class_id == PERSON_ID)))\
\
        # labels: show track id + class\
        labels = [\
            f"#\{tid\} \{'ball' if cid == BALL_ID else 'player'\}"\
            for tid, cid in zip(detections.tracker_id, detections.class_id)\
        ]\
\
        annotated = box_annotator.annotate(frame.copy(), detections)\
        annotated = label_annotator.annotate(annotated, detections, labels)\
\
        writer.write(annotated)\
\
        frame_idx += 1\
        if frame_idx % 50 == 0:\
            print(f"  \{frame_idx\}/\{total\} frames", flush=True)\
\
    cap.release()\
    writer.release()\
\
    # --- the actual measurement: is detection sane? ---\
    if person_counts:\
        arr = np.array(person_counts)\
        print("\\n--- detection sanity check ---")\
        print(f"frames processed:        \{len(arr)\}")\
        print(f"players/frame  mean:     \{arr.mean():.1f\}")\
        print(f"players/frame  min/max:  \{arr.min()\} / \{arr.max()\}")\
        print(f"frames with <10 players: \{int(np.sum(arr < 10))\}  "\
              f"(\{100*np.mean(arr < 10):.0f\}%)")\
        print(f"\\nannotated video written to: \{output_path\}")\
        print("Expect ~22 players + refs on a full-pitch frame. Big shortfalls "\
              "= detection struggling (try a larger model or check footage).")\
\
\
if __name__ == "__main__":\
    p = argparse.ArgumentParser()\
    p.add_argument("source", help="path to input clip (mp4)")\
    p.add_argument("-o", "--output", default="tracked.mp4")\
    p.add_argument("-m", "--model", default="yolov8n",\
                   help="yolov8n/s/m/l/x \'97 bigger = better but slower")\
    p.add_argument("-c", "--conf", type=float, default=0.3,\
                   help="detection confidence threshold")\
    args = p.parse_args()\
    main(args.source, args.output, args.model, args.conf)}