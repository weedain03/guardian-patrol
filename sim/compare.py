"""주행 방식 네 가지를 같은 조건에서 돌려 궤적과 오차를 비교한다.

  python -m sim.compare              시뮬레이션을 돌려 CSV와 그림을 만든다
  python -m sim.compare --plot-only  저장된 CSV로 그림만 다시 그린다
"""
from __future__ import annotations

import argparse
import csv
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from guardian_patrol.config import load_config
from guardian_patrol.controller import Gains
from guardian_patrol.patrol import State

from .baseline import BaselineController
from .run import CONFIG, distance_to_line, simulate

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "patrol_runs.csv"
OLD_DENSE, OLD, LINE_PD, LINE_PID = "2025년 방식, 지점 17개", "2025년 방식, 지점 4개", "직선 추종 PD, 지점 4개", "직선 추종 PID, 지점 4개"
METHODS = {OLD_DENSE: "#f47230", OLD: "#f47230", LINE_PD: "#00b894", LINE_PID: "#257de0"}
# 2025년 최종 코드가 쓴 촘촘한 순찰 지점
DENSE_ROUTE = [
    (0.30, 0.05), (0.30, 0.41), (0.30, 0.68), (0.30, 0.95), (0.56, 0.95), (0.82, 0.95), (1.08, 0.95), (1.18, 0.95), (1.34, 0.95),
    (1.60, 0.95), (1.60, 0.65), (1.60, 0.35), (1.60, 0.05), (1.34, 0.05), (1.08, 0.05), (0.82, 0.05), (0.56, 0.05),
]
KOREAN_FONTS = ["Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic", "AppleGothic", "Malgun Gothic"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"


def _use_baseline(patrol) -> None:
    patrol.controller = BaselineController()
    patrol.goal_radius = 0.08  # 당시 값


def _use_dense_route(patrol) -> None:
    _use_baseline(patrol)
    patrol.route = DENSE_ROUTE * 2 + DENSE_ROUTE[:1]


def run(method: str) -> list[tuple]:
    rows = []

    def record(now, world, patrol, person, detector) -> bool:
        x, y, _ = world.robot_pose()
        # 첫 지점까지 가는 길과 멈춰 있는 동안은 직선 오차를 재지 않는다.
        measured = patrol.state is State.PATROL and patrol.index > 0
        error = distance_to_line((x, y), patrol.leg_start, patrol.goal) if measured else math.nan
        rows.append((method, f"{now:.2f}", f"{x:.4f}", f"{y:.4f}", "" if math.isnan(error) else f"{error * 100:.2f}"))
        return True

    options = {
        OLD_DENSE: {"setup": _use_dense_route},
        OLD: {"setup": _use_baseline},
        LINE_PD: {"gains": Gains(ki_ang=0.0)},
        LINE_PID: {},
    }
    result = simulate(on_step=record, **options[method])
    if not result.finished:
        raise RuntimeError(f"{method}: 순찰을 끝내지 못했습니다.")
    return rows


def load() -> dict[str, dict[str, list[float]]]:
    runs = {name: {"t": [], "x": [], "y": [], "error": []} for name in METHODS}
    with open(CSV_PATH, encoding="utf-8") as file:
        for row in csv.DictReader(file):
            data = runs[row["method"]]
            data["t"].append(float(row["time_s"]))
            data["x"].append(float(row["x_m"]))
            data["y"].append(float(row["y_m"]))
            data["error"].append(float(row["error_cm"] or "nan"))
    return runs


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    installed = {font.name for font in font_manager.fontManager.ttflist}
    korean = [name for name in KOREAN_FONTS if name in installed]

    plt.rcParams.update({
        "font.family": [*korean, "sans-serif"],
        "axes.unicode_minus": False, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 11,
    })
    return plt


def _summary(errors: list[float]) -> str:
    values = [e for e in errors if not math.isnan(e)]
    return f"평균 {sum(values) / len(values):.1f} cm, 최대 {max(values):.1f} cm"


def plot_paths(runs, waypoints, path: Path) -> None:
    plt = _pyplot()
    figure, axes = plt.subplots(2, 2, figsize=(11, 8.2), sharex=True, sharey=True, layout="constrained")
    for axis, (name, color) in zip(axes.flat, METHODS.items()):
        data = runs[name]
        points = DENSE_ROUTE if name == OLD_DENSE else waypoints
        loop = [*points, points[0]]
        axis.plot(*zip(*loop), color="#8a8a8a", linewidth=1.4, linestyle=(0, (4, 3)), label="목표 직선")
        axis.plot(data["x"], data["y"], color=color, linewidth=2, label="로봇이 지나간 길")
        axis.scatter(*zip(*points), s=46, color=INK, zorder=3, label="순찰 지점")
        axis.set_title(f"{name}\n", loc="left", fontweight="bold", fontsize=13)
        axis.text(0, 1.03, f"{_summary(data['error'])}, {data['t'][-1]:.0f}초", transform=axis.transAxes, color=MUTED)
        axis.set_aspect("equal")
        axis.legend(loc="center", frameon=False, fontsize=10)
    for axis in axes[1]:
        axis.set_xlabel("x (m)")
    for axis in axes[:, 0]:
        axis.set_ylabel("y (m)")
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def plot_errors(runs, path: Path) -> None:
    plt = _pyplot()
    figure, axes = plt.subplots(4, 1, figsize=(11, 8), sharex=True, sharey=True, layout="constrained")
    top = 1.08 * max(e for data in runs.values() for e in data["error"] if not math.isnan(e))
    for axis, (name, color) in zip(axes, METHODS.items()):
        data = runs[name]
        axis.plot(data["t"], data["error"], color=color, linewidth=2)
        axis.fill_between(data["t"], data["error"], color=color, alpha=0.12, linewidth=0)
        measured = [t for t, e in zip(data["t"], data["error"]) if not math.isnan(e)]
        stop, resume = max(zip(measured, measured[1:]), key=lambda pair: pair[1] - pair[0])
        axis.text((stop + resume) / 2, 7, "쓰러짐\n감지로 정지", ha="center", va="center", color=MUTED, fontsize=9)
        axis.set_title(name, loc="left", fontweight="bold", fontsize=12)
        axis.set_title(_summary(data["error"]), loc="right", color=MUTED, fontsize=11)
        axis.set_ylim(0, top)
        axis.margins(x=0.01)
    figure.supylabel("직선에서 벗어난 거리 (cm)", color=MUTED, fontsize=11)
    axes[-1].set_xlabel("시간 (초)")
    figure.savefig(path, dpi=130, facecolor="white")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="주행 방식 비교")
    parser.add_argument("--plot-only", action="store_true", help="저장된 CSV로 그림만 다시 그린다")
    args = parser.parse_args()

    if not args.plot_only:
        with ProcessPoolExecutor(len(METHODS), mp_context=get_context("spawn")) as pool:
            results = list(pool.map(run, METHODS))
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file, lineterminator="\n")
            writer.writerow(["method", "time_s", "x_m", "y_m", "error_cm"])
            for rows in results:
                writer.writerows(rows)

    runs = load()
    waypoints = [tuple(p) for p in load_config(CONFIG)["patrol"]["waypoints"]]
    plot_paths(runs, waypoints, ROOT / "docs" / "trajectory.png")
    plot_errors(runs, ROOT / "docs" / "line_error.png")
    for name, data in runs.items():
        print(f"{name}: {_summary(data['error'])}, {data['t'][-1]:.0f}초")


if __name__ == "__main__":
    main()
