"""
Tile animation results into one looping MP4 + GIF for the README (each tile: video, label, AU combination).

    python demo/make_demo_grid.py --videos a.mp4 b.mp4 c.mp4 \
        --labels "Laugh" "Surprise" "Sadness" --aus "6+12+25+26" "1+2+5+25+26" "1+4+15" \
        --cols 3 --out assets/demo_people

Writes <out>.mp4 (full size) and <out>.gif (--gif_scale, --colors). All videos are cut to the shortest one.
Needs numpy, Pillow and ffmpeg (imageio-ffmpeg's binary is used if installed).
"""
import argparse
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import imageio_ffmpeg
    FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
except ImportError:
    FFMPEG = 'ffmpeg'


def font(size, bold=True):
    for name in (['DejaVuSans-Bold.ttf', 'Arial Bold.ttf', 'arialbd.ttf'] if bold else ['DejaVuSans.ttf', 'Arial.ttf']):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def probe(path):
    out = subprocess.run([FFMPEG, '-i', path], capture_output=True, text=True).stderr
    for line in out.splitlines():
        if 'Video:' in line:
            for tok in line.replace(',', ' ').split():
                if 'x' in tok and tok.split('x')[0].isdigit() and tok.split('x')[1].isdigit():
                    return int(tok.split('x')[0]), int(tok.split('x')[1])
    raise SystemExit(f'cannot read {path}')


def read_rgb(path):
    w, h = probe(path)
    raw = subprocess.run([FFMPEG, '-v', 'error', '-i', path, '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'],
                         capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def main(a):
    n = len(a.videos)
    labels = a.labels or [''] * n
    aus = a.aus or [''] * n
    if len(labels) != n or len(aus) != n:
        raise SystemExit('--labels / --aus need one entry per video')
    tile, cols = a.tile, a.cols
    rows = (n + cols - 1) // cols
    lab_h = (tile // 5) & ~1 if any(labels) or any(aus) else 0
    W, H = cols * tile, rows * (tile + lab_h)
    big = font(max(12, tile // 13))

    def au_font(text):  # largest bold font (<= tile // 15) that fits the tile width
        for size in range(tile // 15, 8, -1):
            f = font(size)
            if f.getlength(text) <= tile - 10:
                return f
        return font(8)

    base = Image.new('RGB', (W, H), (18, 18, 18))
    d = ImageDraw.Draw(base)
    for i in range(n):
        x, y = (i % cols) * tile, (i // cols) * (tile + lab_h) + tile
        if labels[i]:
            d.text((x + tile // 2, y + lab_h * 0.32), labels[i], fill=(255, 255, 255), font=big, anchor='mm')
        if aus[i]:
            t = '+'.join('AU' + s.strip() for s in aus[i].replace('AU', '').split('+'))
            d.text((x + tile // 2, y + lab_h * 0.74), t, fill=(255, 214, 102), font=au_font(t), anchor='mm')
    base = np.asarray(base).copy()

    vids = [read_rgb(v) for v in a.videos]
    T = min(len(v) for v in vids)
    p = subprocess.Popen([FFMPEG, '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}',
                          '-r', str(a.fps), '-i', '-', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
                          '-preset', 'veryfast', '-movflags', '+faststart', a.out + '.mp4'], stdin=subprocess.PIPE)
    for t in range(T):
        fr = base.copy()
        for i, v in enumerate(vids):
            x, y = (i % cols) * tile, (i // cols) * (tile + lab_h)
            fr[y:y + tile, x:x + tile] = np.asarray(Image.fromarray(v[t]).resize((tile, tile), Image.LANCZOS))
        p.stdin.write(fr.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit('ffmpeg failed')
    scale = f'scale=iw*{a.gif_scale}:-1:flags=lanczos'
    subprocess.run([FFMPEG, '-v', 'error', '-y', '-i', a.out + '.mp4', '-vf',
                    f'{scale},split[x][y];[x]palettegen=max_colors={a.colors}:stats_mode=diff[p];'
                    f'[y][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle', a.out + '.gif'], check=True)
    print(f'{a.out}.mp4 / .gif: {W}x{H}, {T} frames')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', nargs='+', required=True)
    ap.add_argument('--labels', nargs='*', default=None)
    ap.add_argument('--aus', nargs='*', default=None, help='AU combination per tile, e.g. 6+12+25')
    ap.add_argument('--cols', type=int, default=3)
    ap.add_argument('--tile', type=int, default=256)
    ap.add_argument('--fps', type=float, default=20)
    ap.add_argument('--gif_scale', type=float, default=0.75)
    ap.add_argument('--colors', type=int, default=160)
    ap.add_argument('--out', required=True, help='output path without extension')
    main(ap.parse_args())
