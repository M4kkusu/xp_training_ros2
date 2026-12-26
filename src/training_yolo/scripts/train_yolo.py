#!/usr/bin/env python3
"""Fine-tune YOLO26n on the synthetic cargo-label dataset and export ONNX.

Run on Windows with CUDA (PyTorch + ultralytics installed):
    python scripts/train_yolo.py --epochs 40
"""

import argparse
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(HERE / 'weights' / 'yolo26n.pt'),
                    help='pretrained weights (downloaded automatically if missing)')
    ap.add_argument('--data', default=str(HERE / 'data' / 'data.yaml'))
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--imgsz', type=int, default=640)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='0')
    ap.add_argument('--name', default='cargo_yolo26n')
    args = ap.parse_args()

    # Ultralytics resolves a relative 'path' against CWD, so always write an
    # absolute path matching the current OS (Windows for training, WSL for data gen).
    data_path = Path(args.data).resolve()
    data_cfg = yaml.safe_load(data_path.read_text(encoding='utf-8'))
    data_cfg['path'] = str(data_path.parent)
    data_path.write_text(yaml.safe_dump(data_cfg, sort_keys=False), encoding='utf-8')
    args.data = str(data_path)

    model_path = Path(args.model)
    if not model_path.is_file():
        # Ultralytics downloads the official pretrained yolo26n.pt into CWD
        print(f'pretrained weights {model_path} missing; downloading yolo26n.pt ...')
        model = YOLO('yolo26n.pt')
        model_path.parent.mkdir(parents=True, exist_ok=True)
        if Path('yolo26n.pt').is_file():
            shutil.copy2('yolo26n.pt', model_path)
    else:
        model = YOLO(str(model_path))

    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        name=args.name,
        project=str(HERE / 'runs'),
        pretrained=True,
        workers=0,          # Windows uses spawn for multiprocessing
        plots=False,
        exist_ok=True,
        verbose=True,
    )
    metrics = getattr(results, 'results_dict', results)
    if isinstance(metrics, dict):
        print(f'mAP50={metrics.get("metrics/mAP50(B)", float("nan")):.4f} '
              f'mAP50-95={metrics.get("metrics/mAP50-95(B)", float("nan")):.4f}')

    best = Path(results.save_dir) / 'weights' / 'best.pt'
    out_pt = HERE / 'weights' / 'best.pt'
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, out_pt)
    print(f'copied {best} -> {out_pt}')

    # ONNX for the ROS 2 node on WSL (cv2.dnn, no torch required)
    onnx_dir = HERE / 'weights' / 'onnx_export'
    out_onnx = HERE / 'weights' / 'best.onnx'
    try:
        exported = Path(YOLO(str(out_pt)).export(format='onnx', imgsz=args.imgsz, simplify=False))
        if exported.resolve() != out_onnx.resolve():
            shutil.copy2(exported, out_onnx)
        print(f'exported ONNX -> {out_onnx}')
    except Exception as e:
        print(f'ONNX export skipped: {e} (install onnx>=1.12,<2.0 and re-run export)')


if __name__ == '__main__':
    main()
