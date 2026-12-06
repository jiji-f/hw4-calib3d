"""Воспроизведение экспериментов HW4 на архиве и трёх парах курса."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from calib3d import (calibrate, calibration_report, detect_board, disparity_metrics,
                     plane_measure, point_cloud, read_image, reprojection_errors,
                     sgbm, stereo_depth, write_ply)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def camera_experiment(folder, out, square_m):
    scale = 1.0 if square_m is None else square_m
    unit = 'square' if square_m is None else 'm'
    objects, images, size, names = detect_board(folder, 7, 7, scale)
    measurement_name = 'IMG_5093.jpg'
    held_out = names.index(measurement_name)
    measurement_objects = objects.pop(held_out)
    measurement_corners = images.pop(held_out)
    names.pop(held_out)

    full = calibration_report(objects, images, size, max_error=1.6)
    if square_m is None:
        full['tvecs_squares'] = full.pop('tvecs_m')
    full.update(image_names=names, image_size=list(size), square_m=square_m,
                columns=7, rows=7, held_out=measurement_name,
                detection_failed=sorted({p.name for p in folder.glob('*.jpg')} -
                                        set(names) - {measurement_name}))
    small_indices = full['kept_indices'][::2]
    small = calibrate([objects[i] for i in small_indices],
                      [images[i] for i in small_indices], size)
    full['subset'] = dict(image_names=[names[i] for i in small_indices],
                          rms_px=small[0], K=small[1].tolist(),
                          distortion=small[2].ravel().tolist())
    save_json(out / 'camera.json', full)

    K, dist = np.asarray(full['K']), np.asarray(full['distortion'])
    frame = read_image(folder / measurement_name)
    cv2.imwrite(str(out / 'undistort.jpg'), np.hstack((frame, cv2.undistort(frame, K, dist))))
    corners = measurement_corners.reshape(-1, 2)
    endpoints = [21, 27]
    fit = np.ones(49, dtype=bool)
    fit[endpoints] = False
    ok, rvec, tvec = cv2.solvePnP(measurement_objects[fit], corners[fit], K, dist)
    if not ok:
        raise ValueError('Не удалось оценить позу кадра измерения')
    pixels = corners[endpoints]
    points = plane_measure(pixels, K, dist, rvec, tvec)
    length = float(np.linalg.norm(points[1] - points[0]))
    save_json(out / 'measurement.json', dict(
        image=measurement_name, unit=unit, K=K.tolist(), distortion=dist.tolist(),
        rvec=rvec.ravel().tolist(), tvec=tvec.ravel().tolist(), pixels=pixels.tolist(),
        pose_rms_px=float(reprojection_errors([measurement_objects[fit]], [corners[fit]],
                                              K, dist, [rvec], [tvec])[0]),
        length=length, nominal_board_length=6 * scale,
        relative_error_vs_nominal_pct=100 * abs(length / (6 * scale) - 1),
        board_origin_distance=float(np.linalg.norm(tvec)), axial_distance=float(tvec[2, 0]),
    ))
    a, b = [tuple(point) for point in np.rint(pixels).astype(int)]
    cv2.line(frame, a, b, (0, 0, 255), 3, cv2.LINE_AA)
    for endpoint in (a, b):
        cv2.circle(frame, endpoint, 7, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.imwrite(str(out / 'measurement.jpg'), frame)


def map_image(values, valid):
    scaled = cv2.normalize(values[valid], None, 25, 255, cv2.NORM_MINMAX)
    gray = np.zeros(values.shape, dtype=np.uint8)
    gray[valid] = scaled.ravel().astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~valid] = 0
    return colored


def stereo_experiment(samples, out):
    summary = {}
    for folder in sorted(samples.glob('case[123]')):
        target = out / folder.name
        target.mkdir(exist_ok=True)
        left, right = (read_image(folder / name) for name in ('left.png', 'right.png'))
        gray_l, gray_r = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in (left, right)]
        shifts = []
        for y in (16, 44, 72):
            for x in (80, 140, 200):
                template = gray_l[y:y+9, x:x+9]
                scores = cv2.matchTemplate(gray_r[y-4:y+13, x-24:x+9], template,
                                           cv2.TM_CCOEFF_NORMED)
                _, _, _, (u, v) = cv2.minMaxLoc(scores)
                shifts.append([24 - u, v - 4])

        with np.load(folder / 'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'].astype(bool), data['K']
            focal, baseline, offset = K[0, 0], float(data['baseline_m']), float(data['doffs'])
        truth_depth = stereo_depth(truth, focal, baseline, offset)
        runs = []
        for num, block in ((16, 3), (16, 5), (32, 5), (32, 7), (64, 5)):
            disparity = sgbm(left, right, num, block)
            metrics = disparity_metrics(disparity, truth, valid)
            runs.append(dict(num_disparities=num, block_size=block, P1=8*block**2,
                             P2=32*block**2, **metrics))
            if (num, block) != (32, 5):
                continue
            depth = stereo_depth(disparity, focal, baseline, offset)
            matched = valid & np.isfinite(depth)
            np.savez_compressed(target / 'result.npz', disparity=disparity, depth_m=depth,
                                gt_valid=valid, matched=matched)
            write_ply(target / 'cloud.ply', point_cloud(depth, K), left)
            cv2.imwrite(str(target / 'disparity.png'), map_image(disparity, np.isfinite(disparity)))
            cv2.imwrite(str(target / 'depth.png'), map_image(depth, np.isfinite(depth)))
            cv2.imwrite(str(target / 'coverage.png'), matched.astype(np.uint8) * 255)
            comparison = dict(gt_mean_m=float(truth_depth[valid].mean()),
                              predicted_mean_m=float(depth[matched].mean()),
                              mae_m=float(np.abs(truth_depth[matched] - depth[matched]).mean()),
                              coverage_pct=100 * float(matched.sum() / valid.sum()))
            save_json(target / 'metrics.json', {**metrics, **comparison})
        summary[folder.name] = dict(template_shifts_px=shifts, runs=runs, depth=comparison)
    save_json(out / 'stereo-comparison.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--square-m', type=float, help='Измеренная сторона клетки в метрах')
    parser.add_argument('--boards', type=Path, default=Path('data/boards'))
    default_samples = Path('sample_data') if Path('sample_data').is_dir() else Path('../sample_data')
    parser.add_argument('--samples', type=Path, default=default_samples)
    parser.add_argument('--out', type=Path, default=Path('out'))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    camera_experiment(args.boards, args.out, args.square_m)
    stereo_experiment(args.samples, args.out)


if __name__ == '__main__':
    main()
