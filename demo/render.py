"""Render deterministic frames, independent of browser timing."""

import base64
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import imageio_ffmpeg
from PIL import Image
from playwright.sync_api import sync_playwright

root = Path(__file__).parent.resolve()
fps = 24
with sync_playwright() as pw:
    browser = pw.chromium.launch()
    page = browser.new_page(viewport={"width": 1080, "height": 1200})
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto((root / "Film.html").as_uri())
    page.wait_for_timeout(250)
    assert not errors, errors
    page.locator("button").first.click()
    assert page.locator("button").first.inner_text() == "Play"
    page.locator("button").last.click()

    def frame(t):
        return base64.b64decode(
            page.evaluate(
                """t=>{window.frame(t);return document.querySelector('canvas').toDataURL('image/jpeg',.94).split(',')[1]}""",
                t,
            )
        )

    if "--video" in sys.argv:
        cmd = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-r",
            str(fps),
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-preset",
            "veryfast",
            "-movflags",
            "+faststart",
            "-metadata",
            "artist=Oswald Jaures KOFFI",
            "-metadata",
            "title=ClimateFinance",
            str(root / "ClimateFinance.mp4"),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
            for i in range(24 * fps):
                proc.stdin.write(frame(i / fps))
            proc.stdin.close()
            assert proc.wait() == 0
    else:
        sheet = Image.new("RGB", (1350, 450))
        for i in range(3):
            pic = Image.open(BytesIO(frame(i * 8 + 6.25)))
            sheet.paste(pic.resize((450, 450)), (450 * i, 0))
        sheet.save(root / "preview.jpg", quality=95)
    assert not errors, errors
    browser.close()
