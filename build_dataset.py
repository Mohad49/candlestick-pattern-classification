"""Label chart patterns on OHLC data (gold and other instruments) with geometric rules and render them as clean candle images."""
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import numpy as np
import pandas as pd

WINDOW = 60          # bars per image
PIVOT = 4            # a pivot is the extreme of +-PIVOT bars
IMG_PX = 224
SEED = 42
ROOT = Path(__file__).parent
OUT = ROOT / "dataset"


def pivots(values, sign):
    """Indices of local maxima (sign=1) or minima (sign=-1)."""
    v = sign * values
    return [i for i in range(PIVOT, len(v) - PIVOT)
            if v[i] == v[i - PIVOT:i + PIVOT + 1].max() and v[i] > v[i - PIVOT:i].max()]


def first_break(close, start, stop, level_at, direction):
    """First bar in [start, stop) closing beyond the level (direction: -1 below, +1 above)."""
    for i in range(start, min(stop, len(close))):
        if direction * (close[i] - level_at(i)) > 0:
            return i
    return None


def find_events(high, low, close, atr):
    """Return (label, first_bar, confirmation_bar) for every rule match.

    Every check uses bars up to the confirmation bar, plus PIVOT bars of context for the
    pivots, which always precede it.
    """
    peaks, troughs = pivots(high, 1), pivots(low, -1)
    events = []

    for a, i in enumerate(peaks):
        for j in peaks[a + 1:]:
            if not 10 <= j - i <= 35:
                continue
            neck_i = i + int(np.argmin(low[i:j + 1]))
            neck = low[neck_i]
            height = (high[i] + high[j]) / 2 - neck
            if height < 3 * atr[j] or abs(high[i] - high[j]) > 0.15 * height:
                continue
            if high[i + 1:j].max() > min(high[i], high[j]):
                continue
            prior = low[max(0, i - 20):i]
            if len(prior) == 0 or high[i] - prior.min() < height:   # needs a prior advance
                continue
            brk = first_break(close, j + 1, j + 16, lambda _: neck, -1)
            if brk is None or brk < j + PIVOT or high[j + 1:brk + 1].max() > high[j]:
                continue
            events.append(("double_top", i, brk))

    for left, head, right in zip(peaks, peaks[1:], peaks[2:]):
        if not 15 <= right - left <= 45:
            continue
        t1 = left + int(np.argmin(low[left:head + 1]))
        t2 = head + int(np.argmin(low[head:right + 1]))
        if t2 == t1:
            continue
        slope = (low[t2] - low[t1]) / (t2 - t1)
        neckline = lambda k: low[t1] + slope * (k - t1)
        height = high[head] - neckline(head)
        if height < 3 * atr[right]:
            continue
        if min(high[head] - high[left], high[head] - high[right]) < 0.2 * height:
            continue
        if abs(high[left] - high[right]) > 0.25 * height or abs(low[t2] - low[t1]) > 0.35 * height:
            continue
        brk = first_break(close, right + 1, right + 16, neckline, -1)
        if brk is None or brk < right + PIVOT or high[right + 1:brk + 1].max() > high[right]:
            continue
        events.append(("head_shoulders", left, brk))

    for a, first in enumerate(peaks):
        top = [first]
        for p in peaks[a + 1:]:
            if p - first > 45:
                break
            level = high[top].mean()
            if abs(high[p] - level) <= 0.7 * atr[p]:
                top.append(p)
            elif high[p] > level:
                break
        if len(top) < 2 or top[-1] - first < 14:
            continue
        lows = [t for t in troughs if first < t < top[-1] + 12]
        if len(lows) < 2:
            continue
        if not all(low[y] > low[x] + 0.3 * atr[y] for x, y in zip(lows, lows[1:])):
            continue
        if low[lows[-1]] - low[lows[0]] < 1.5 * atr[lows[-1]]:
            continue
        level = high[top].max()
        if level - low[lows[0]] < 3 * atr[lows[0]]:
            continue
        start = max(top[-1], lows[-1]) + 1
        brk = first_break(close, start, start + 15, lambda _: level, 1)
        if brk is None:
            continue
        events.append(("ascending_triangle", first, brk))

    return events


def build_samples(df, source, rng):
    high, low, close = df.High.to_numpy(), df.Low.to_numpy(), df.Close.to_numpy()
    prev = np.r_[close[0], close[:-1]]
    tr = np.maximum(high - low, np.maximum(abs(high - prev), abs(low - prev)))
    atr = pd.Series(tr).rolling(14, min_periods=1).mean().to_numpy()

    events = find_events(high, low, close, atr)
    # share of flat (no range) candles up to each bar, to reject windows with missing quotes
    flat = np.r_[0, np.cumsum(high == low)]
    usable = lambda s, e: (flat[e] - flat[s]) <= 0.1 * WINDOW
    samples, kept = [], []
    for label, first, brk in sorted(events, key=lambda e: e[2]):
        # a few bars after confirmation so the break is not always on the last candle
        end = brk + 1 + int(rng.integers(0, 6))
        start = end - WINDOW
        if start < 0 or end > len(df) or first < start or not usable(start, end):
            continue
        # one image per event: skip windows that mostly repeat an earlier labelled one
        if any(abs(end - e) < WINDOW // 2 for _, e in kept):
            continue
        kept.append((label, end))
        samples.append((label, start, end))

    # "none": non-overlapping windows that contain no confirmed pattern of any class
    negatives = []
    for start in range(0, len(df) - WINDOW + 1, WINDOW):
        end = start + WINDOW
        if usable(start, end) and not any(first < end and brk >= start for _, first, brk in events):
            negatives.append(("none", start, end))
    return [dict(label=l, source=source, start=df.index[s], end=df.index[e - 1], i0=s, i1=e)
            for l, s, e in samples + negatives]


def render(window, path):
    colors = mpf.make_marketcolors(up="#26a69a", down="#ef5350", edge="inherit", wick="inherit")
    style = mpf.make_mpf_style(marketcolors=colors, facecolor="white", figcolor="white", gridstyle="")
    fig = plt.figure(figsize=(IMG_PX / 100, IMG_PX / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    mpf.plot(window, type="candle", ax=ax, style=style, volume=False)
    ax.set_axis_off()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def main():
    rng = np.random.default_rng(SEED)
    frames, rows = {}, []
    for csv in sorted((ROOT / "data").glob("*.csv")):
        source = csv.stem                       # e.g. gold_1d
        frames[source] = pd.read_csv(csv, index_col="Date", parse_dates=True).iloc[:-1]  # last bar may be unfinished
        rows += build_samples(frames[source], source, rng)

    meta = pd.DataFrame(rows)
    # keep "none" no larger than twice the biggest pattern class
    cap = 2 * meta[meta.label != "none"].label.value_counts().max()
    none = meta[meta.label == "none"]
    if len(none) > cap:
        meta = meta.drop(none.sample(len(none) - cap, random_state=SEED).index)
    meta = meta.sort_values("end").reset_index(drop=True)

    paths = []
    shutil.rmtree(OUT, ignore_errors=True)
    for n, row in meta.iterrows():
        folder = OUT / row.label
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{row.source}_{row.start:%Y%m%d%H}.png"
        render(frames[row.source].iloc[row.i0:row.i1], path)
        paths.append(path.relative_to(ROOT).as_posix())
    meta["path"] = paths
    meta[["instrument", "timeframe"]] = meta.source.str.split("_", expand=True)
    meta.drop(columns=["i0", "i1", "source"]).to_csv(OUT / "labels.csv", index=False)
    print(meta.groupby(["instrument", "label"]).size().unstack(fill_value=0))
    print(meta.label.value_counts())


if __name__ == "__main__":
    main()
