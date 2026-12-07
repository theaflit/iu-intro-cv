# -*- coding: utf-8 -*-
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    # центроид, масштаб, матрица T, преобразованные точки
    points = np.asarray(points, np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Некорректные точки')
    center = points.mean(0)
    distance = np.linalg.norm(points-center, axis=1).mean()
    if distance <= 1e-12:
        raise ValueError('Совпадающие точки')
    scale = np.sqrt(2)/distance
    T = np.array([[scale, 0, -scale*center[0]], [0, scale, -scale*center[1]], [0, 0, 1]])
    return (points-center)*scale, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    # A, SVD, денормализация; проверить ранг
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4:
        raise ValueError('Нужно не менее четырёх пар точек')
    p, T1 = normalize_points(src)
    q, T2 = normalize_points(dst)
    x, y = p.T
    u, v = q.T
    z, o = np.zeros(len(p)), np.ones(len(p))
    A = np.empty((2*len(p), 9))
    A[::2] = np.column_stack([-x, -y, -o, z, z, z, u*x, u*y, u])
    A[1::2] = np.column_stack([z, z, z, -x, -y, -o, v*x, v*y, v])
    _, singular, Vt = np.linalg.svd(A, full_matrices=len(p)==4)
    if singular[7] <= singular[0]*max(A.shape)*np.finfo(float).eps:
        raise ValueError('Вырожденная конфигурация')
    H = np.linalg.solve(T2, Vt[-1].reshape(3, 3) @ T1)
    if abs(H[2, 2]) <= 1e-12*np.linalg.norm(H) or np.linalg.matrix_rank(H) < 3:
        raise ValueError('Вырожденная гомография')
    return H/H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    # выборка 4, ошибка репроекции, лучшая маска, уточнение
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2 or len(src) < 4 or threshold <= 0 or iterations < 1:
        raise ValueError('Некорректные параметры RANSAC')
    rng = np.random.default_rng(seed)
    best, best_score, limit = None, (0, -np.inf), iterations
    for i in range(iterations):
        if i >= limit:
            break
        indices = rng.choice(len(src), 4, replace=False)
        try:
            H = dlt(src[indices], dst[indices])
        except (ValueError, np.linalg.LinAlgError):
            continue
        errors = np.linalg.norm(project(src, H)-dst, axis=1)
        mask = errors <= threshold
        count = int(mask.sum())
        score = (count, -float(errors[mask].sum()))
        if count >= 4 and score > best_score:
            best, best_score = mask, score
            probability = (count/len(src))**4
            if probability >= 1:
                limit = min(limit, max(20, i+1))
            elif probability > 0:
                limit = min(limit, max(20, int(np.ceil(np.log(0.001)/np.log1p(-probability)))))
    if best is None:
        raise ValueError('Гомография не найдена')
    for _ in range(3):
        H = dlt(src[best], dst[best])
        mask = np.linalg.norm(project(src, H)-dst, axis=1) <= threshold
        if mask.sum() < 4:
            raise ValueError('Недостаточно инлаеров')
        if np.array_equal(mask, best):
            return H, mask
        best = mask
    H = dlt(src[best], dst[best])
    mask = np.linalg.norm(project(src, H)-dst, axis=1) <= threshold
    if mask.sum() < 4:
        raise ValueError('Недостаточно инлаеров')
    return H, mask


def make_detector(detector):
    if detector == 'sift':
        return cv2.SIFT_create(nfeatures=1600), cv2.NORM_L2
    if detector == 'orb':
        return cv2.ORB_create(nfeatures=3000), cv2.NORM_HAMMING
    raise ValueError('Неизвестный детектор')


def get_features(image, extractor, max_side=None):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    h, w = gray.shape
    if max_side and max(h, w) > max_side:
        scale = max_side/max(h, w)
        gray = cv2.resize(gray, (round(w*scale), round(h*scale)), interpolation=cv2.INTER_AREA)
    keypoints, descriptors = extractor.detectAndCompute(gray, None)
    if descriptors is None or len(keypoints) < 4:
        raise ValueError('Недостаточно признаков')
    points = np.float64([k.pt for k in keypoints])*[w/gray.shape[1], h/gray.shape[0]]
    return points, descriptors


def match_features(first, second, norm, ratio):
    p, d1 = first
    q, d2 = second
    pairs = cv2.BFMatcher(norm).knnMatch(d1, d2, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio*n.distance]
    if len(good) < 4:
        raise ValueError('Недостаточно соответствий')
    return p[[m.queryIdx for m in good]], q[[m.trainIdx for m in good]]


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    # детектор, подходящая норма, knnMatch и ratio test
    extractor, norm = make_detector(detector)
    return match_features(get_features(image1, extractor), get_features(image2, extractor), norm, ratio)


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    # общий холст, сдвиг, маски покрытия и взвешенная сумма
    if not images or len(images) != len(transforms):
        raise ValueError('Некорректный набор кадров')
    bounds = np.concatenate([project(image_corners(image), H) for image, H in zip(images, transforms)])
    if not np.isfinite(bounds).all():
        raise ValueError('Бесконечный холст')
    lower = np.floor(bounds.min(0)+1e-8).astype(int)
    upper = np.ceil(bounds.max(0)-1e-8).astype(int)
    w, h = upper-lower+1
    if w <= 0 or h <= 0 or w*h > 50_000_000:
        raise ValueError('Недопустимый размер холста')
    shift = np.array([[1., 0, -lower[0]], [0, 1., -lower[1]], [0, 0, 1.]])
    total = np.zeros((h, w, 3), np.float32)
    weights = np.zeros((h, w), np.float32)
    for image, H in zip(images, transforms):
        M = shift @ H
        coverage = cv2.warpPerspective(np.ones(image.shape[:2], np.uint8), M, (w, h), flags=cv2.INTER_NEAREST)
        weight = cv2.distanceTransform(np.pad(coverage, 1), cv2.DIST_L2, 3)[1:-1, 1:-1]
        warped = cv2.warpPerspective(image, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        total += warped*weight[:, :, None]
        weights += weight
    image = total/np.maximum(weights[:, :, None], 1e-8)
    return np.clip(np.rint(image), 0, 255).astype(np.uint8), shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    # сгладить углы, затем восстановить H своим DLT
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должна быть от 0 до 1')
    if previous is None or alpha == 1:
        return current
    points = (1-alpha)*project(corners, previous)+alpha*project(corners, current)
    return dlt(corners, points)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    # варп текстуры и отдельной маски, альфа-композитинг
    if not 0 <= opacity <= 1:
        raise ValueError('opacity должна быть от 0 до 1')
    h, w = frame.shape[:2]
    warped = cv2.warpPerspective(texture, H, (w, h), borderMode=cv2.BORDER_REPLICATE)
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], np.float32), H, (w, h))*opacity
    mask = mask[:, :, None]
    return np.clip(np.rint(frame*(1-mask)+warped*mask), 0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0, center=False):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    if center:
        anchor = np.linalg.inv(transforms[len(transforms)//2])
        transforms = [anchor @ H for H in transforms]
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False, metrics=None, stationary=None):
    if not 0 <= alpha <= 1:
        raise ValueError('alpha должна быть от 0 до 1')
    extractor, norm = make_detector(detector)
    reference_features = get_features(reference, extractor, 640)
    corners = image_corners(reference)
    # Текстура масштабируется в размер опорного изображения.
    tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
    trajectory = []
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 15
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_features(reference_features, get_features(frame, extractor, 640), norm, 0.75)
                H, mask = ransac_homography(a, b, iterations=150)
                projected = project(corners, H)
                polygon = projected.astype(np.float32)
                area = cv2.contourArea(polygon, oriented=True)
                if mask.sum() < 8 or mask.mean() < 0.25 or not np.isfinite(projected).all() or not cv2.isContourConvex(polygon) or not 100 < area < 4*frame.shape[0]*frame.shape[1]:
                    raise ValueError('Ненадёжная локализация цели')
                previous = smooth_homography(previous, H, corners, alpha)
                frame = overlay(frame, tex, previous)
                tracked += 1
            except (ValueError, np.linalg.LinAlgError):
                previous = None  # При потере цели старую H не рисуем.
            trajectory.append(None if previous is None else project(corners, previous).tolist())
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    result = dict(frames=count, tracked=tracked, fps=count/elapsed, tracked_percent=100*tracked/count, source_fps=source_fps, duration_s=count/source_fps)
    if stationary is not None:
        start, end = stationary
        segment = trajectory[start:end]
        differences = [np.asarray(b)-np.asarray(a) for a, b in zip(segment, segment[1:]) if a is not None and b is not None]
        result.update(stationary_frames=[start, end], stationary_pairs=len(differences), jitter_rms_px=float(np.sqrt(np.mean(np.sum(np.square(differences), axis=2)))) if differences else None)
    if metrics:
        path = Path(metrics)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dict(result=result, corners=trajectory), ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return result


def main():
    cv2.setNumThreads(2)
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--center', action='store_true')
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--metrics')
    p.add_argument('--stationary', nargs=2, type=int)
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed, center=args.center)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, detector=args.detector, alpha=args.alpha, display=args.display,
                          metrics=args.metrics, stationary=args.stationary)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
