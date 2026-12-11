import numpy as np, imageio.v3 as iio, glob, os, cv2
import os; OUT = os.environ.get('OUT', 'compare_out'); os.makedirs(OUT, exist_ok=True)
names = sorted({os.path.basename(p).rsplit('_', 1)[0] for p in glob.glob('' + OUT + '/*_vispy.png')})
rows, stats = [], []
for n in names:
    a = iio.imread(f'{OUT}/{n}_vispy.png').astype(np.int16)
    b = iio.imread(f'{OUT}/{n}_pygfx.png').astype(np.int16)
    d = np.abs(a - b).max(-1)
    stats.append((n, d.mean(), np.percentile(d, 99), (d > 32).mean() * 100))
    heat = cv2.applyColorMap(np.clip(d * 4, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    row = np.concatenate([a, b, heat], 1).astype(np.uint8)
    row = cv2.resize(row, (row.shape[1] * 260 // row.shape[0], 260), interpolation=cv2.INTER_AREA)
    cv2.putText(row, n, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
    rows.append(row)
w = max(r.shape[1] for r in rows)
rows = [np.pad(r, ((0, 4), (0, w - r.shape[1]), (0, 0))) for r in rows]
iio.imwrite(OUT + '/compare_montage.png', np.concatenate(rows, 0))
for n, m, p99, frac in stats:
    print(f'{n:24s} mean|d|={m:5.2f}  p99={p99:5.0f}  px>32: {frac:5.2f}%')
