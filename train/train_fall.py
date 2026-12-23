"""쓰러짐 분류 모델을 평가하고 학습한다.

연속 촬영한 데이터라 앞뒤 사진이 거의 같다. 무작위로 나누면 같은 자세가 학습과
시험에 함께 들어가 점수가 부풀려진다. 그래서 촬영 순서대로 구간을 끊어 한 구간씩
시험하고, 그 구간의 앞뒤 사진도 학습에서 뺀다.

사용법: python -m train.train_fall
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from guardian_patrol.fall import MODEL_PATH, normalize_pose, torso_angle

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "poses.csv"
FRAME_SIZE = (640, 480)  # 데이터는 0~1로 저장되어 있어 원래 가로세로 비율로 되돌린다
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
BLOCKS = 10  # 쓰러짐과 서 있음을 각각 몇 구간으로 나눌지
GAP = 15     # 시험 구간 앞뒤로 학습에서 빼는 사진 수

MODELS = {
    "로지스틱 회귀": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    ),
    "결정 트리": lambda: DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced", random_state=0),
    "랜덤 포레스트": lambda: RandomForestClassifier(
        200, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=4
    ),
}


def load_data() -> tuple[np.ndarray, np.ndarray]:
    table = pd.read_csv(DATA_PATH)
    columns = [f"{axis}{joint}" for joint in range(17) for axis in "xy"]
    points = table[columns].to_numpy().reshape(-1, 17, 2) * FRAME_SIZE
    return points, (table["label"] == "falldown").to_numpy()


def capture_folds(labels: np.ndarray):
    """(학습, 시험) 번호를 차례로 돌려준다. 데이터는 촬영 순서로 정렬되어 있다."""
    for label in (True, False):
        for block in np.array_split(np.flatnonzero(labels == label), BLOCKS):
            train = np.ones(len(labels), bool)
            train[max(0, block[0] - GAP):block[-1] + GAP + 1] = False
            yield np.flatnonzero(train), block


def with_mirror(poses: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """좌우를 뒤집은 자세를 더해 한쪽으로 치우치지 않게 한다."""
    mirrored = poses[:, MIRROR] * [-1, 1]
    return np.concatenate([poses, mirrored]).reshape(-1, 34), np.concatenate([labels, labels])


def report(name: str, predicted: np.ndarray, labels: np.ndarray, hard: np.ndarray) -> None:
    print(f"{name}\t정확도 {(predicted == labels).mean():.1%}\t놓침 {(labels & ~predicted).sum()}"
          f"\t오경보 {(~labels & predicted).sum()}\t규칙이 놓친 자세 {(hard & predicted).sum()}/{hard.sum()}")


def main() -> None:
    points, labels = load_data()
    poses = np.array([normalize_pose(p) for p in points])
    print(f"쓰러짐 {labels.sum()}장, 서 있음 {(~labels).sum()}장")

    rule = np.array([torso_angle(p) < 45 for p in points])
    hard = labels & ~rule  # 규칙이 놓친 쓰러짐
    report("각도 규칙", rule, labels, hard)

    for name, make_model in MODELS.items():
        predicted = np.zeros(len(labels), bool)
        for train, test in capture_folds(labels):
            model = make_model().fit(*with_mirror(poses[train], labels[train]))
            predicted[test] = model.predict(poses[test].reshape(len(test), -1))
        report(name, predicted, labels, hard)

    final = MODELS["로지스틱 회귀"]().fit(*with_mirror(poses, labels))
    scaler, classifier = final[0], final[1]
    MODEL_PATH.write_text(json.dumps({
        "mean": scaler.mean_.round(6).tolist(),
        "std": scaler.scale_.round(6).tolist(),
        "weights": classifier.coef_[0].round(6).tolist(),
        "bias": round(float(classifier.intercept_[0]), 6),
    }, indent=1) + "\n", encoding="utf-8")
    print(f"저장: {MODEL_PATH}")


if __name__ == "__main__":
    main()
