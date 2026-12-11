import numpy as np

from tribuutscan import markers as mk


def sticker(img, x, y, dot, ring, sx=1.0):
    """Paint a white dot in a black ring (ellipse when sx != 1) on a grey image."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    d = np.hypot((xx - x) / sx, yy - y)
    img[d <= ring] = 20
    img[d <= dot] = 230


def test_finds_round_and_tilted_markers():
    img = np.full((200, 300), 120.0)
    sticker(img, 80.3, 90.6, 8, 13)
    sticker(img, 200, 100, 7, 12, sx=1.8)  # seen at an angle
    found = sorted(mk.detect(img))
    assert len(found) == 2
    assert abs(found[0][0] - 80.3) < 0.5 and abs(found[0][1] - 90.6) < 0.5


def test_ignores_edges_and_glints():
    img = np.full((200, 300), 20.0)
    img[:, 150:] = 230  # a bright half: an edge, not a marker
    img[100, 60] = 255  # a one-pixel glint
    assert mk.detect(img) == []


def test_white_check_from_yuyv_bytes():
    """A live frame has only YUYV bytes: detect_fast's white check must refuse a tinted dot there too, exactly
    as with the RGB image (without it the board's white squares passed as markers, 2026-12-11)."""
    from tribuutscan.image import yuyv_to_rgb
    h, w = 240, 320
    luma = np.full((h, w), 60.0)
    sticker(luma, 80, 120, 9, 15)   # white
    sticker(luma, 220, 120, 9, 15)  # the same in a tint
    yuyv = np.zeros((h, w // 2, 4), np.uint8)
    y = np.clip(luma, 0, 255).astype(np.uint8)
    yuyv[..., 0], yuyv[..., 2] = y[:, 0::2], y[:, 1::2]
    yuyv[..., 1] = yuyv[..., 3] = 128
    yuyv[:, 100:, 3] = 200  # a red-tinted right side (V)
    raw = yuyv.tobytes()
    luma8 = np.frombuffer(raw, np.uint8)[0::2].reshape(h, w)
    by_rgb = mk.detect_fast(luma8, yuyv_to_rgb(raw, w, h))
    assert mk.detect_fast(luma8, yuyv=raw) == by_rgb
    assert len(by_rgb) == 1 and abs(by_rgb[0][0] - 80) < 2
    assert len(mk.detect_fast(luma8)) == 2  # (no colour: both pass)
