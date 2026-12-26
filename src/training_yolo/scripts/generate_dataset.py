#!/usr/bin/env python3
"""Generate a YOLO detection dataset of cargo boxes using the four label textures
from training_sim/assets/labels.

The images emulate the Gazebo RGBD camera (640x360, horizontal FOV 1.2 rad)
looking down at 0.20 m cardboard boxes with the label texture on all six faces.

Run on Windows (needs numpy + opencv-python + pillow):
    python scripts/generate_dataset.py
"""

import argparse
import math
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLASSES = ['food', 'tool', 'instrument', 'medicine']
W, H = 640, 360
FOV_X = 1.2
FX = (W / 2.0) / math.tan(FOV_X / 2.0)
FY = FX
BOX = 0.20                    # field.yaml box_size
FLOOR = (0.887, 0.808, 0.318)  # sampled from real Gazebo camera frame
WALL = (0.88, 0.48, 0.20)      # orange wall under ambient lighting


def bgr(rgb):
    return tuple(int(255 * c) for c in rgb[::-1])


def load_textures(labels_dir):
    out = {}
    for name in CLASSES:
        im = Image.open(labels_dir / f'{name}.png').convert('RGB')
        out[name] = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    return out


def cube_faces(center):
    """Return (normal, [4 corner vertices]) for the 6 faces of an axis-aligned cube."""
    x, y, z = center
    h = BOX / 2.0
    v = [
        (x - h, y - h, z - h), (x + h, y - h, z - h),
        (x + h, y + h, z - h), (x - h, y + h, z - h),
        (x - h, y - h, z + h), (x + h, y - h, z + h),
        (x + h, y + h, z + h), (x - h, y + h, z + h),
    ]
    return [
        ((0, 0, 1),  [v[4], v[5], v[6], v[7]]),   # top
        ((0, 0, -1), [v[3], v[2], v[1], v[0]]),   # bottom
        ((1, 0, 0),  [v[1], v[2], v[6], v[5]]),   # +x
        ((-1, 0, 0), [v[3], v[0], v[4], v[7]]),   # -x
        ((0, 1, 0),  [v[2], v[3], v[7], v[6]]),   # +y
        ((0, -1, 0), [v[0], v[1], v[5], v[4]]),   # -y
    ]


def project(pts, cam_pos, pitch, yaw):
    """Pinhole projection. Camera looks along +X tilted down by pitch."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy_, sy_ = math.cos(yaw), math.sin(yaw)
    d = (cp * cy_, cp * sy_, -sp)          # forward
    r = (-sy_, cy_, 0.0)                   # right
    down = (-sp * cy_, -sp * sy_, -cp)     # down
    res = []
    depths = []
    for p in pts:
        v = (p[0] - cam_pos[0], p[1] - cam_pos[1], p[2] - cam_pos[2])
        zc = v[0] * d[0] + v[1] * d[1] + v[2] * d[2]
        depths.append(zc)
        if zc <= 0.05:
            res.append(None)
        else:
            xc = v[0] * r[0] + v[1] * r[1] + v[2] * r[2]
            yc = v[0] * down[0] + v[1] * down[1] + v[2] * down[2]
            res.append((W / 2 + FX * xc / zc, H / 2 + FY * yc / zc))
    return res, depths


def background(rng, pitch):
    """Yellow floor + distant orange wall, with soft lighting gradient and noise."""
    img = np.zeros((H, W, 3), dtype=np.uint8)
    # horizon position from camera pitch (rough approximation)
    horizon = int(H / 2 - FY * math.tan(pitch))
    horizon = max(-40, min(H + 40, horizon))
    for y in range(H):
        if y < horizon:
            t = max(0.0, min(1.0, (y - (horizon - 100)) / 100.0))
            c = tuple(int(255 * (WALL[i] * (0.75 + 0.25 * t))) for i in range(3))
        else:
            t = (y - horizon) / max(1, H - horizon)
            c = tuple(int(255 * (FLOOR[i] * (0.78 + 0.22 * t))) for i in range(3))
        img[y, :, :] = c[::-1]
    # subtle floor texture / tile lines
    noise = np.random.normal(0, 3.0, (H, W, 1))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.line(img, (0, max(0, horizon)), (W, max(0, horizon)), bgr(WALL), 1)
    return img


def paste_face(img, corners, tex, rng):
    """Perspective-warp a label texture onto a projected quad."""
    if any(c is None for c in corners):
        return
    src = np.float32([[0, 0], [tex.shape[1] - 1, 0],
                      [tex.shape[1] - 1, tex.shape[0] - 1], [0, tex.shape[0] - 1]])
    dst = np.float32(corners)
    if cv2.contourArea(dst) < 12:
        return
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(mask, np.int32(dst), 255)
    img[mask > 0] = warped[mask > 0]


def make_image(rng, textures, out_img_path, out_lbl_path):
    pitch = rng.uniform(0.55, 1.05)         # real Gazebo camera looks down ~47 deg
    yaw = rng.uniform(-0.35, 0.35)
    cam_pos = (0.0, 0.0, rng.uniform(0.45, 0.65))
    img = background(rng, pitch)
    # the robot arm occasionally appears at the top of the real camera frame
    if rng.random() < 0.7:
        arm_x = int(W / 2 + rng.uniform(-35, 35))
        arm_w = rng.randint(50, 95)
        arm_h = rng.randint(90, 150)
        cv2.fillConvexPoly(img, np.int32([
            (arm_x - arm_w // 2, 0), (arm_x + arm_w // 2, 0),
            (arm_x + arm_w // 3, arm_h), (arm_x - arm_w // 3, arm_h),
        ]), (150, 138, 132))

    n_boxes = rng.choices([1, 2, 3, 4], weights=[35, 35, 20, 10])[0]
    boxes = []
    for _ in range(n_boxes):
        dist = rng.uniform(0.55, 2.4)
        lat = rng.uniform(-0.9, 0.9)
        # world position along camera forward direction (approximate)
        d = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), -math.sin(pitch))
        cx = cam_pos[0] + dist * d[0] + rng.uniform(-0.12, 0.12)
        cy = cam_pos[1] + dist * d[1] + rng.uniform(-0.12, 0.12)
        cx += -math.sin(yaw) * lat
        cy += math.cos(yaw) * lat
        cls = rng.randrange(len(CLASSES))
        rot = rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2])  # label orientation
        boxes.append(((cx, cy, BOX / 2 + 0.001), cls, rot))

    # painter's algorithm: sort faces by average depth (far to near)
    draw_list = []
    visible = {}   # box_id -> (cls, list of visible face polygons)
    for box_id, (center, cls, rot) in enumerate(boxes):
        tex = textures[CLASSES[cls]]
        if rot:
            tex = np.rot90(tex, k=int(round(rot / (math.pi / 2)))).copy()
        if rng.random() < 0.5:
            tex = cv2.flip(tex, 1)
        for normal, verts in cube_faces(center):
            to_cam = (cam_pos[0] - center[0], cam_pos[1] - center[1],
                      cam_pos[2] - center[2])
            if sum(normal[i] * to_cam[i] for i in range(3)) <= 0:
                continue
            pts2d, depths = project(verts, cam_pos, pitch, yaw)
            if any(p is None for p in pts2d):
                continue
            draw_list.append((sum(depths) / 4.0, pts2d, tex))
            visible.setdefault(box_id, (cls, []))[1].append(pts2d)
    draw_list.sort(key=lambda item: item[0], reverse=True)

    for _, pts2d, tex in draw_list:
        paste_face(img, pts2d, tex, rng)

    # lighting, blur, noise and JPEG-like degradation
    gain = rng.uniform(0.78, 1.18)
    bias = rng.uniform(-12, 12)
    img = np.clip(img.astype(np.float32) * gain + bias, 0, 255).astype(np.uint8)
    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.4, 1.0))
    img = np.clip(img.astype(np.float32) + np.random.normal(0, 4.0, img.shape), 0, 255).astype(np.uint8)

    # build YOLO labels: one box per cargo, bounding all visible faces
    lines = []
    for cls, polys in visible.values():
        xs = [p[0] for poly in polys for p in poly]
        ys = [p[1] for poly in polys for p in poly]
        x1, x2 = max(0.0, min(xs)), min(float(W), max(xs))
        y1, y2 = max(0.0, min(ys)), min(float(H), max(ys))
        bw, bh = x2 - x1, y2 - y1
        if bw < 12 or bh < 12 or bw * bh < 400:
            continue
        # keep only reasonably visible boxes
        if (bw * bh) / (W * H) > 0.55:
            continue
        xc = ((x1 + x2) / 2) / W
        yc = ((y1 + y2) / 2) / H
        lines.append(f'{cls} {xc:.6f} {yc:.6f} {bw / W:.6f} {bh / H:.6f}')

    cv2.imwrite(str(out_img_path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    out_lbl_path.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
    return len(lines)


def main():
    here = Path(__file__).resolve().parent.parent
    labels_dir = here.parent / 'training_sim' / 'assets' / 'labels'
    if not labels_dir.is_dir():
        labels_dir = Path('F:/xp_test/training_ws/src/training_sim/assets/labels')
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels-dir', type=Path, default=labels_dir)
    ap.add_argument('--out', type=Path, default=here / 'data')
    ap.add_argument('--train', type=int, default=1000)
    ap.add_argument('--val', type=int, default=200)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    textures = load_textures(args.labels_dir)
    print(f'textures: {list(textures)} from {args.labels_dir}')

    for split, count in (('train', args.train), ('val', args.val)):
        img_dir = args.out / 'images' / split
        lbl_dir = args.out / 'labels' / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        total = 0
        for i in range(count):
            stem = f'{split}_{i:05d}'
            total += make_image(rng, textures, img_dir / f'{stem}.jpg', lbl_dir / f'{stem}.txt')
        print(f'{split}: {count} images, {total} boxes')

    data_yaml = args.out / 'data.yaml'
    data_yaml.write_text(
        "path: .\n"          # relative to data.yaml so it works on both Windows and WSL
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n" + ''.join(f'  {i}: {c}\n' for i, c in enumerate(CLASSES)),
        encoding='utf-8',
    )
    print(f'wrote {data_yaml}')


if __name__ == '__main__':
    main()
