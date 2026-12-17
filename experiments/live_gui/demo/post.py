"""Turn a raw 25 fps WebM screen recording into a README-ready MP4.

Setup and every verdict play at real speed; the stretch between Run and each verdict is sped up so it lasts at most
FAST_TARGET_S, with a visible "×N" badge while it is. Usage: python post.py raw.webm out.mp4 'MARKS-json' poster.png ["title" "subtitle"]

With a title, the clip opens on a CARD_S title card: its own last frame, dimmed, under the title. Players that show the first frame
as the preview (GitHub's inline player) then show that card instead of the page loading.
"""
import json
import sys

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FAST_TARGET_S, LEAD_S, HOLD_BEFORE_S, OUT_FPS, CARD_S = 14.0, 1.5, 1.0, 25, 1.6


def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def plan(marks, duration):
    """[(start, end, speed)] covering the whole recording."""
    segments, cursor = [], 0.0
    runs = [t for k, t in marks if k == "run"]
    verdicts = [t for k, t in marks if k == "verdict"]
    for run, verdict in zip(runs, verdicts):
        fast_from, fast_to = run + LEAD_S, verdict - HOLD_BEFORE_S
        if fast_to - fast_from > 4:
            speed = max(2, int(np.ceil((fast_to - fast_from) / FAST_TARGET_S)))
            segments += [(cursor, fast_from, 1), (fast_from, fast_to, speed)]
            cursor = fast_to
    segments.append((cursor, duration, 1))
    return segments


def card(last, title, subtitle):
    """The title card: the clip's last frame, dimmed, with the title and subtitle on a band."""
    image = Image.fromarray((np.asarray(last, dtype=np.float32) * 0.35).astype(np.uint8))
    d = ImageDraw.Draw(image)
    big, small = font(56), font(26)
    width = max(d.textlength(title, font=big), d.textlength(subtitle, font=small))
    x0, y0 = (image.width - width) / 2, image.height / 2 - 70
    d.rounded_rectangle((x0 - 48, y0 - 40, x0 + width + 48, y0 + 150), radius=18, fill=(15, 18, 23))
    d.text((image.width / 2, y0 + 10), title, font=big, fill=(255, 255, 255), anchor="mt")
    d.text((image.width / 2, y0 + 92), subtitle, font=small, fill=(155, 164, 176), anchor="mt")
    return np.asarray(image)


def main(src, dst, marks_json, poster, title=None, subtitle=""):
    marks = json.loads(marks_json)
    probe = av.open(src)
    vs = probe.streams.video[0]
    duration, last = 0.0, None
    for f in probe.decode(vs):
        duration, last = max(duration, float(f.time)), f
    last = last.to_ndarray(format="rgb24")
    probe.close()
    segments = plan(marks, duration)
    verdict_times = [t for k, t in marks if k == "verdict"]
    poster_t = duration - 1.0
    badge_font = font(30)
    container = av.open(src)
    decoded = container.decode(container.streams.video[0])
    current = next(decoded)
    upcoming = next(decoded, None)
    out = av.open(dst, "w")
    stream = out.add_stream("libx264", rate=OUT_FPS)
    stream.width, stream.height, stream.pix_fmt = current.width, current.height, "yuv420p"
    stream.options = {"crf": "24", "preset": "slow", "movflags": "+faststart"}
    written, saved = 0, False
    if title:
        frame = av.VideoFrame.from_ndarray(card(last, title, subtitle), format="rgb24")
        for _ in range(round(CARD_S * OUT_FPS)):
            for packet in stream.encode(frame):
                out.mux(packet)
            written += 1
    for start, end, speed in segments:
        t = start
        while t < end:
            while upcoming is not None and float(upcoming.time) <= t:
                current, upcoming = upcoming, next(decoded, None)
            image = current.to_ndarray(format="rgb24")
            if not saved and float(current.time) >= poster_t:
                Image.fromarray(image).save(poster); saved = True
            if speed > 1:
                pil = Image.fromarray(image)
                d = ImageDraw.Draw(pil)
                label = f"×{speed} speed"
                w = d.textlength(label, font=badge_font)
                x0, y0 = pil.width - w - 52, pil.height - 70
                d.rounded_rectangle((x0 - 16, y0 - 10, x0 + w + 16, y0 + 40), radius=10, fill=(15, 18, 23))
                d.text((x0, y0 - 2), label, font=badge_font, fill=(255, 255, 255))
                image = np.asarray(pil)
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                out.mux(packet)
            written += 1
            t += speed / OUT_FPS
    for packet in stream.encode():
        out.mux(packet)
    out.close()
    if not saved:
        Image.fromarray(current.to_ndarray(format="rgb24")).save(poster)
    print(json.dumps(dict(raw_s=round(duration, 1), out_s=round(written / OUT_FPS, 1),
                          segments=[(round(a, 1), round(b, 1), s) for a, b, s in segments])))


if __name__ == "__main__":
    main(*sys.argv[1:7])
