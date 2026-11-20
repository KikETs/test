"""Figures 3 and 5: replace the '50 ns' MD labels with '3 × 100 ns' (three independent packings, 100 ns each).
Only the label text is repainted; the font size is matched to the glyph height of the original label.
usage: make_figure35_revised.py <dir with submitted image3.tiff and image5.tiff>"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = Path(sys.argv[1]); OUT = Path(__file__).resolve().parent / 'figures'
FONT = 'arialbd.ttf'

def glyph_box(arr, bg, tol=60):
    diff = np.abs(arr.astype(int) - np.array(bg)).sum(axis=2) > tol
    ys, xs = np.nonzero(diff)
    return xs.min(), ys.min(), xs.max(), ys.max(), diff

def replace(im, region, old, new, align='center', pad=6):
    x0, y0, x1, y1 = region
    arr = np.array(im.crop(region))
    corners = np.concatenate([arr[:3, :3].reshape(-1, 3), arr[-3:, -3:].reshape(-1, 3)])
    bg = tuple(int(v) for v in np.median(corners, axis=0))
    bx0, by0, bx1, by1, mask = glyph_box(arr, bg)
    ink = tuple(int(v) for v in np.median(arr[mask], axis=0))
    g = arr[mask]; core = g[g.sum(axis=1) <= np.percentile(g.sum(axis=1), 30)]
    ink = tuple(int(v) for v in np.median(core, axis=0))      # glyph core colour (antialiased edges excluded)
    h = by1 - by0 + 1
    size = 10
    while True:   # match the full-height glyph box of the original string
        f = ImageFont.truetype(FONT, size); b = f.getbbox(old)
        if b[3] - b[1] >= h: break
        size += 1
    d = ImageDraw.Draw(im)
    d.rectangle([x0 + bx0 - pad, y0 + by0 - pad, x0 + bx1 + pad, y0 + by1 + pad], fill=bg)
    b = d.multiline_textbbox((0, 0), new, font=f, spacing=int(size * 0.35)); w = b[2] - b[0]
    if align == 'center':
        cx = x0 + (bx0 + bx1) / 2; tx = cx - w / 2 - b[0]
    else:
        tx = x0 + bx0 - b[0]
    ty = y0 + by0 - f.getbbox(old)[1]
    d.multiline_text((tx, ty), new, font=f, fill=ink, spacing=int(size * 0.35))
    return dict(bg=bg, ink=ink, size=size, old_w=bx1 - bx0, new_w=w)

im3 = Image.open(SRC / 'image3.tiff').convert('RGB')                          # 3720 x 2877
print('fig3', replace(im3, (2250, 1660, 2670, 1750), '50 ns MD', '3 × 100 ns MD'))
im3.save(OUT / 'Figure3_revised.png', dpi=(600, 600)); im3.save(OUT / 'Figure3_revised.tif', dpi=(600, 600), compression='tiff_lzw')

im5 = Image.open(SRC / 'image5.tiff').convert('RGB')                          # 3720 x 1261
print('fig5', replace(im5, (3195, 675, 3620, 750), '50 ns production', '3 × 100 ns\nproduction', align='left'))
im5.save(OUT / 'Figure5_revised.png', dpi=(600, 600)); im5.save(OUT / 'Figure5_revised.tif', dpi=(600, 600), compression='tiff_lzw')
