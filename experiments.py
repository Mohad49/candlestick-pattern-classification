"""3 image representations x 3 classifiers, evaluated on a chronological hold-out."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
SIZE = 128
SEED = 42
TEST_FRACTION = 0.25


def raw(gray):
    return cv2.resize(gray, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def processed(gray):
    """Otsu threshold (candles white on black), closing to join broken wicks, resize."""
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def hog_features(image):
    return hog(image, orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2), block_norm="L2-Hys")


REPRESENTATIONS = {
    "raw": lambda g: raw(g).ravel() / 255.0,
    "processed": lambda g: processed(g).ravel() / 255.0,
    "hog": lambda g: hog_features(processed(g)),
}

MODELS = {
    "KNN": (Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": [3, 5, 9, 15], "clf__weights": ["uniform", "distance"]}),
    "SVM": (Pipeline([("scale", StandardScaler()), ("clf", SVC(class_weight="balanced"))]),
            [{"clf__kernel": ["linear"], "clf__C": [0.001, 0.01, 1]},
             {"clf__kernel": ["rbf"], "clf__C": [1, 10, 100], "clf__gamma": ["scale"]}]),
    "RandomForest": (Pipeline([("clf", RandomForestClassifier(class_weight="balanced", random_state=SEED))]),
                     {"clf__n_estimators": [300], "clf__max_depth": [None, 12], "clf__min_samples_leaf": [1, 3]}),
}


def time_split(meta):
    """Train windows end before the cutoff, test windows start at/after it; straddling windows are dropped."""
    cutoff = meta.end.quantile(1 - TEST_FRACTION)
    return (meta.end < cutoff).to_numpy(), (meta.start >= cutoff).to_numpy(), cutoff


def bootstrap_ci(y, pred, labels, n=2000):
    rng = np.random.default_rng(SEED)
    scores = [f1_score(y[i], pred[i], labels=labels, average="macro", zero_division=0)
              for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.percentile(scores, [2.5, 97.5])


def save_processing_example(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    _, hog_image = hog(processed(gray), orientations=9, pixels_per_cell=(16, 16),
                       cells_per_block=(2, 2), visualize=True)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for ax, image, title in zip(axes, [cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB), raw(gray),
                                       processed(gray), hog_image],
                                ["original", "raw (grayscale)", "processed", "HOG"]):
        ax.imshow(image, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "processing_steps.png", dpi=130)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    meta = pd.read_csv(ROOT / "dataset/labels.csv", parse_dates=["start", "end"])
    grays = [cv2.imread(str(ROOT / p), cv2.IMREAD_GRAYSCALE) for p in meta.path]
    y = meta.label.to_numpy()
    labels = sorted(set(y))
    train, test, cutoff = time_split(meta)
    groups = meta.end.dt.to_period("Q").astype(str).to_numpy()   # same quarter never in two folds
    gold = (meta.instrument == "gold").to_numpy()[test]
    print(f"cutoff {cutoff}  train {train.sum()}  test {test.sum()} (gold {gold.sum()})")
    print(pd.DataFrame({"train": pd.Series(y[train]).value_counts(), "test": pd.Series(y[test]).value_counts()}))

    dummy = DummyClassifier(strategy="most_frequent").fit(y[train].reshape(-1, 1), y[train])
    base = dummy.predict(y[test].reshape(-1, 1))
    rows = [dict(input="-", model="majority baseline", test_accuracy=accuracy_score(y[test], base),
                 test_macro_f1=f1_score(y[test], base, labels=labels, average="macro", zero_division=0))]
    report, matrices = [], {}
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

    for rep, extract in REPRESENTATIONS.items():
        X = np.array([extract(g) for g in grays], dtype=np.float32)
        for name, (pipeline, grid) in MODELS.items():
            search = GridSearchCV(pipeline, grid, cv=cv, scoring="f1_macro", n_jobs=4)
            search.fit(X[train], y[train], groups=groups[train])
            pred = search.predict(X[test])
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[test], pred, labels=labels, average="macro", zero_division=0)
            low, high = bootstrap_ci(y[test], pred, labels)
            rows.append(dict(
                input=rep, model=name,
                cv_macro_f1=search.best_score_, cv_std=search.cv_results_["std_test_score"][search.best_index_],
                test_accuracy=accuracy_score(y[test], pred), test_macro_precision=precision,
                test_macro_recall=recall, test_macro_f1=f1, f1_ci_low=low, f1_ci_high=high,
                gold_test_macro_f1=f1_score(y[test][gold], pred[gold], labels=labels, average="macro",
                                            zero_division=0),
                best_params=str(search.best_params_)))
            report.append(f"=== {rep} + {name} ===\n" +
                          classification_report(y[test], pred, labels=labels, zero_division=0))
            matrices[rep, name] = (y[test], pred)
            print(f"{rep:10s} {name:13s} cv {search.best_score_:.3f}  test {f1:.3f}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "results.csv", index=False)
    (RESULTS / "per_class_report.txt").write_text("\n".join(report), encoding="utf-8")

    fig, axes = plt.subplots(3, 3, figsize=(14, 13))
    short = {"ascending_triangle": "asc. tri.", "double_top": "double top", "head_shoulders": "H&S", "none": "none"}
    for ax, ((rep, name), (truth, pred)) in zip(axes.ravel(), matrices.items()):
        ConfusionMatrixDisplay.from_predictions(truth, pred, labels=labels, display_labels=[short[l] for l in labels],
                                                ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{rep} + {name}")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrices.png", dpi=110)
    plt.close(fig)

    save_processing_example(ROOT / meta.path[meta.label == "head_shoulders"].iloc[0])

    # contact sheet + CSV for the manual label check (research question 4)
    check = meta.groupby("label").sample(12, random_state=SEED)
    fig, axes = plt.subplots(len(labels), 12, figsize=(24, 9))
    for ax, (idx, row) in zip(axes.ravel(), check.iterrows()):
        ax.imshow(cv2.cvtColor(cv2.imread(str(ROOT / row.path)), cv2.COLOR_BGR2RGB))
        ax.set_title(f"#{idx} {short[row.label]}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "label_check.png", dpi=100)
    plt.close(fig)
    check[["label", "instrument", "timeframe", "start", "end", "path"]].assign(
        reviewer_verdict="").to_csv(RESULTS / "label_check.csv", index_label="id")

    print(table.drop(columns="best_params").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
