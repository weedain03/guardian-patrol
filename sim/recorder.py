"""순찰 장면을 GIF로 저장한다: 왼쪽은 전체 모습, 오른쪽은 로봇 카메라와 판단 결과."""
from __future__ import annotations

from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

from guardian_patrol.fall import PoseClassifier, torso_angle, torso_visible
from guardian_patrol.patrol import State

BONES = [(5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
GREEN, RED, INK, PAPER = (30, 140, 90), (205, 50, 40), (35, 40, 45), (246, 246, 243)
FONTS = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf",
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "C:/Windows/Fonts/malgunbd.ttf",
]
SAVE_EVERY = 8  # 0.4초마다 한 장씩 담고 4배속으로 재생한다
LAST_LEG = 5    # 한 바퀴만 담는다


def _font(size: int):
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def _image(frame) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


class Recorder:
    def __init__(self, path: Path):
        self.path = path
        self.frames: list[Image.Image] = []
        self._trail: list[tuple[float, float, float]] = []
        self._count = 0
        self._big, self._small = _font(23), _font(16)

    def __call__(self, now, world, patrol, person, detector) -> bool:
        x, y, _ = world.robot_pose()
        self._trail.append((x, y, 0.002))
        if patrol.index < LAST_LEG and self._count % SAVE_EVERY == 0:
            self.frames.append(self._draw(now, world, patrol, person, detector))
        self._count += 1
        return True

    def _draw(self, now, world, patrol, person, detector) -> Image.Image:
        canvas = Image.new("RGB", (960, 480), PAPER)
        scene = _image(world.render("overview"))
        draw = ImageDraw.Draw(scene)
        if len(self._trail) > 1:
            trail = world.project("overview", self._trail)[0]
            draw.line([tuple(p) for p in trail], fill=GREEN, width=3)
        draw.text((12, 8), "MuJoCo 시뮬레이션", font=self._small, fill=INK)
        canvas.paste(scene, (0, 0))

        view = _image(world.render("robot"))
        visible = person is not None and torso_visible(person)
        fallen = visible and detector.is_fallen(person)
        if visible:
            draw = ImageDraw.Draw(view)
            for a, b in BONES:
                if person[a, 2] and person[b, 2]:
                    draw.line([tuple(person[a, :2]), tuple(person[b, :2])], fill=RED if fallen else GREEN, width=5)
        canvas.paste(view.resize((304, 228)), (648, 34))

        draw = ImageDraw.Draw(canvas)
        draw.text((650, 8), "로봇 카메라", font=self._small, fill=INK)
        if visible:
            draw.text((650, 276), f"상체 각도 {torso_angle(person):.0f}도", font=self._small, fill=INK)
            text = (f"학습 모델: 쓰러짐 확률 {detector.probability(person):.0%}"
                    if isinstance(detector, PoseClassifier) else f"각도 규칙: {'쓰러짐' if fallen else '정상'}")
            draw.text((650, 302), text, font=self._small, fill=RED if fallen else INK)
        else:
            draw.text((650, 276), "사람이 보이지 않음", font=self._small, fill=INK)
        color = RED if patrol.state in (State.FALL_STOP, State.LOST) else GREEN
        draw.text((650, 356), patrol.state.value, font=self._big, fill=color)
        draw.text((650, 394), f"{now:.0f}초", font=self._small, fill=INK)
        return canvas

    def close(self) -> None:
        if not self.frames:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        frames = [f.quantize(96, dither=Image.Dither.NONE) for f in self.frames]
        frames[0].save(self.path, save_all=True, append_images=frames[1:], duration=100, loop=0, optimize=True)
        print(f"저장: {self.path}")
