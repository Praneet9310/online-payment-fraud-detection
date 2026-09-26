"""Objective checks on the rendered loop: seam, calm motion, centre cleanliness."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import render_hero_loop as R

R.init_maps()
R.base_field()

fails = []


def check(label, ok, detail=""):
    if not ok:
        fails.append(label)
    print(f"{'PASS' if ok else 'FAIL'}  {label}{('  ' + detail) if detail else ''}")


def luma(f):
    return f.astype(np.float32).mean(axis=2)


print("=== 1. exact loop closure ===")
f0 = R.render_frame(0)
fN = R.render_frame(R.NFRAMES)
seam_exact = float(np.abs(f0.astype(np.int16) - fN.astype(np.int16)).max())
check("frame 450 is bit-identical to frame 0", seam_exact == 0.0, f"max abs diff = {seam_exact}")

print("\n=== 2. no visible jump across the loop point ===")
f448 = R.render_frame(448)
f449 = R.render_frame(449)
inner = float(np.abs(f448.astype(np.int16) - f449.astype(np.int16)).mean())
across = float(np.abs(f449.astype(np.int16) - f0.astype(np.int16)).mean())
check("seam delta matches ordinary frame delta", 0.55 < across / max(inner, 1e-6) < 1.8,
      f"seam={across:.3f} vs interior={inner:.3f} (ratio {across / max(inner, 1e-6):.2f})")

print("\n=== 3. calm, continuous motion (no flashing, no jumps) ===")
idx = list(range(0, R.NFRAMES, 10))
frames = [R.render_frame(i) for i in idx]
lums = [float(luma(f).mean()) for f in frames]
diffs = [float(np.abs(frames[k].astype(np.int16) - frames[k + 1].astype(np.int16)).mean())
         for k in range(len(frames) - 1)]
lo, hi = min(lums), max(lums)
spread = (hi - lo) / max(np.mean(lums), 1e-6)
check("global luminance stays within a tight band", spread < 0.16,
      f"min={lo:.2f} max={hi:.2f} spread={spread * 100:.1f}%")
print(f"      frame-to-frame delta: mean={np.mean(diffs):.3f} max={max(diffs):.3f}")
check("no motion spikes (max delta < 4x mean)", max(diffs) < 4 * np.mean(diffs),
      f"{max(diffs) / np.mean(diffs):.2f}x")

print("\n=== 4. centre is calmer and lower contrast than the edges ===")
yy, xx = np.mgrid[0:R.H, 0:R.W].astype(np.float32)
d = np.sqrt(((xx - R.CLEAN_C[0]) / R.CLEAN_RX) ** 2 + ((yy - R.CLEAN_C[1]) / R.CLEAN_RY) ** 2)
centre = d < 0.55
ring = d > 1.35
cs, rs = [], []
for f in frames:
    L = luma(f)
    cs.append(L[centre].std())
    rs.append(L[ring].std())
c_std, r_std = float(np.mean(cs)), float(np.mean(rs))
check("centre contrast below edge contrast", c_std < r_std * 0.8,
      f"centre std={c_std:.2f} edge std={r_std:.2f} ({c_std / r_std * 100:.0f}%)")
c_lum = float(np.mean([luma(f)[centre].mean() for f in frames]))
r_lum = float(np.mean([luma(f)[ring].mean() for f in frames]))
check("centre is darker than edges so white UI text reads", c_lum < r_lum,
      f"centre={c_lum:.1f} edge={r_lum:.1f}")

print("\n=== 5. exposure is safe for overlaid UI ===")
allmax = max(float(f.max()) for f in frames)
allmin = min(float(f.min()) for f in frames)
hot = float(np.mean([(f > 250).mean() for f in frames]))
black = float(np.mean([(f < 3).mean() for f in frames]))
check("no blown-out highlights", allmax <= 255 and hot < 0.004, f"max={allmax:.0f} hot={hot * 100:.3f}%")
check("no crushed blacks", allmin >= 0 and black < 0.02, f"min={allmin:.0f} black={black * 100:.2f}%")
mean_lum = float(np.mean(lums))
check("overall exposure suits a dark UI backdrop", 18 < mean_lum < 90, f"mean luma={mean_lum:.1f}")

print("\n=== 6. palette discipline ===")
px = np.concatenate([f.reshape(-1, 3)[::37].astype(np.float32) for f in frames])
mr, mg, mb = px[:, 0].mean(), px[:, 1].mean(), px[:, 2].mean()
check("blue/teal dominant (B and G above R)", mb > mr and mg > mr,
      f"R={mr:.1f} G={mg:.1f} B={mb:.1f}")

print("\n=== 7. the suspicious event is brief and localised ===")
ev_lo = int(((R.SUS_P0 - R.EVENT_W) % 1.0) * R.NFRAMES)
ev_hi = ev_lo + int(2 * R.EVENT_W * R.NFRAMES)
scan = list(range(0, R.NFRAMES, 10))
warm, inside = 0, 0
for i, f in zip(scan, frames):
    r, b = f[:, :, 0].astype(np.int16), f[:, :, 2].astype(np.int16)
    frac = float(((r - b) > 25).mean())
    if frac > 0.0004:
        warm += 1
        if ev_lo <= i <= ev_hi:
            inside += 1
check("amber/red appears at all", warm > 0, f"{warm}/{len(scan)} sampled frames show warm pixels")
check("amber/red confined to the event window", inside == warm,
      f"all {warm} warm frames inside p0={R.SUS_P0:.3f}+/-{R.EVENT_W}")
print(f"      event spans frames {ev_lo}..{ev_hi} "
      f"({(time_span := ev_hi - ev_lo) / R.FPS:.2f}s of {R.DURATION:.0f}s)")

print("\n=== 8. event and loop timing ===")
check("event sits mid-loop, away from the seam", 0.2 * R.NFRAMES < ev_lo < 0.8 * R.NFRAMES,
      f"frames {ev_lo}..{ev_hi}")
check("loop is exactly 15.000 s", R.NFRAMES == 450 and R.FPS == 30,
      f"{R.NFRAMES} frames / {R.FPS} fps")

print(f"\n{'ALL CHECKS PASSED' if not fails else str(len(fails)) + ' CHECK(S) FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
