import numpy as np, subprocess, math, sys, textwrap
from PIL import Image, ImageDraw, ImageFont, ImageFilter, ImageOps, ImageEnhance

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
U = ROOT + '/assets/'
W, H, FPS = 1920, 1080, 30
GF = '/usr/share/fonts/truetype/google-fonts/'
F_NAME = ImageFont.truetype(GF + 'Poppins-Bold.ttf', 50)
F_LINE = ImageFont.truetype(GF + 'Poppins-Medium.ttf', 50)
F_BIG = ImageFont.truetype(GF + 'Poppins-Bold.ttf', 130)
F_MID = ImageFont.truetype(GF + 'Poppins-Medium.ttf', 56)
F_SB = ImageFont.truetype(GF + 'Poppins-Bold.ttf', 40)
F_CHESS = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 300)

# ---------- characters ----------
def key(path, keep_center=False):
    """Green-screen cutout. Only green CONNECTED to the outer background is removed, so costume
    details in the exact screen green (Sera's bow) survive when keep_center=True."""
    from scipy.ndimage import binary_dilation, label, center_of_mass
    a = np.array(Image.open(path).convert('RGB')).astype(np.int32)[:, 232:2190]
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    dist = np.sqrt((r - 4) ** 2 + (g - 244) ** 2 + (b - 13) ** 2)
    km = dist < 70
    lab, n = label(km)
    bgl = int(np.bincount(lab.ravel())[1:].argmax()) + 1
    fg = (lab != bgl)[8:-8, 8:-8]
    ys, xs = np.where(fg); ys += 8; xs += 8
    top, bot = ys.min(), ys.max(); left, right = xs.min(), xs.max()
    cxm, hgt, wid = (left + right) / 2, bot - top, right - left
    keep = np.zeros_like(km)
    coms = center_of_mass(km, lab, range(1, n + 1))
    for i, (cy, cx) in enumerate(coms, start=1):
        if i == bgl: continue
        if keep_center and abs(cx - cxm) < 0.12 * wid and top + 0.35 * hgt < cy < top + 0.75 * hgt:
            keep |= lab == i
    alpha = np.clip((dist - 45) * 255 / 55, 0, 255)
    alpha[keep] = 255
    ring = binary_dilation(km & ~keep, iterations=3) & ~keep
    gx = g - np.maximum(r, b)
    g = np.where(ring & (gx > 15), np.maximum(r, b), g)
    alpha = np.where(ring & (gx > 40), alpha * 0.3, alpha)
    alpha = np.where(~keep & (g > 140) & (gx > 90), 0, alpha)
    if not keep_center:  # remove dark-green floor shadows for anyone without green clothes
        alpha = np.where((a[..., 1] - np.maximum(r, b)) > 50, 0, alpha)
    return np.dstack([r, g, b, alpha]).astype(np.uint8)

_cache = {}
def load(fid, hand=None):
    if fid in _cache: return _cache[fid]
    a = key(U + 'characters/' + fid + '.jpg', fid in SERA_IDS); al = a[..., 3]
    ys, xs = np.where(al > 128); bottom = ys.max()
    feet = np.where(al[bottom - 50:bottom + 1].max(axis=0) > 128)[0]
    ax, ay = (feet.min() + feet.max()) / 2, bottom
    x0, y0, x1, y1 = xs.min() - 4, ys.min() - 4, xs.max() + 5, ys.max() + 5
    im = Image.fromarray(a[y0:y1, x0:x1], 'RGBA')
    h = (hand[0] - 232 - x0, hand[1] - y0) if hand else None
    _cache[fid] = {'im': im, 'a': (ax - x0, ay - y0), 'hand': h}
    return _cache[fid]

POSES = {
    'aiden': {'neutral': 'aiden_neutral', 'talk': 'aiden_talk', 'talkclosed': 'aiden_talkclosed', 'blink': 'aiden_blink',
              'shock': 'aiden_shock', 'facepalm': 'aiden_facepalm', 'grin': 'aiden_grin', 'blushtalk': 'aiden_blushtalk'},
    'theo': {'point': ('theo_point', (1378, 612)), 'pointtalk': ('theo_pointtalk', (1360, 660)),
             'pointblink': ('theo_pointblink', (1360, 660)), 'neutral': 'theo_neutral', 'lolly': 'theo_lolly'},
    'sera': {'neutral': 'sera_neutral', 'blink': 'sera_blink', 'angry': 'sera_angry', 'blush': 'sera_blush',
             'smile': 'sera_smile', 'deadpan': 'sera_deadpan', 'rage': 'sera_rage', 'bigeyes': 'sera_bigeyes'},
    'kit': {'neutral': 'kit_neutral', 'blink': 'kit_blink', 'talk': 'kit_talk', 'talkclosed': 'kit_talkclosed',
            'nervous': 'kit_nervous', 'phone': 'kit_phone', 'pose': 'kit_pose', 'grin': 'kit_grin'},
    'juno': {'neutral': 'juno_neutral', 'talk': 'juno_talk', 'talkclosed': 'juno_talkclosed', 'blink': 'juno_blink', 'walk': 'juno_walk'},
    'stu1': {'neutral': 'stu1_neutral'}, 'stu2': {'neutral': 'stu2_neutral'}, 'stu3': {'neutral': 'stu3_neutral'},
}
SERA_IDS = set(POSES['sera'].values())
_sc = {}
def sprite(ch, pose, scale, mirror):
    k = (ch, pose, round(scale, 3), mirror)
    if k in _sc: return _sc[k]
    v = POSES[ch][pose]; fid, hand = (v if isinstance(v, tuple) else (v, None))
    c = load(fid, hand); im = c['im']; ax, ay = c['a']; h = c['hand']
    if mirror:
        im = ImageOps.mirror(im); ax = im.width - ax
        if h: h = (im.width - h[0], h[1])
    im = im.resize((int(im.width * scale), int(im.height * scale)), Image.LANCZOS)
    out = {'im': im, 'a': (ax * scale, ay * scale), 'hand': (h[0] * scale, h[1] * scale) if h else None}
    _sc[k] = out; return out

# ---------- backgrounds ----------
def bgload(fid, y0frac):
    im = Image.open(U + 'backgrounds/' + fid + '.jpg').convert('RGB')
    w, h = im.size; ch = int(w * 9 / 16); y0 = int((h - ch) * y0frac)
    return im.crop((0, y0, w, y0 + ch)).resize((W, H), Image.LANCZOS).filter(ImageFilter.GaussianBlur(1.2))
BG = {
    'council': bgload('council', 0.5), 'hall': bgload('hallway', 0.75), 'school': bgload('school_day', 0.45),
    'black': Image.new('RGB', (W, H), (0, 0, 0)),
}

def make_ticket():
    t = Image.new('RGBA', (230, 112), (0, 0, 0, 0)); d = ImageDraw.Draw(t)
    d.rounded_rectangle((0, 0, 229, 111), 10, fill=(255, 92, 140), outline=(90, 20, 50), width=4)
    d.line((168, 8, 168, 104), fill=(255, 235, 245), width=3)
    d.text((14, 14), 'STARFALL', font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 30), fill='white')
    d.text((14, 54), 'A Love Story', font=ImageFont.truetype(GF + 'Poppins-Medium.ttf', 22), fill=(255, 230, 240))
    d.text((14, 80), 'SAT 7PM', font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 18), fill=(90, 20, 50))
    d.text((180, 40), '01', font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 22), fill='white')
    pair = Image.new('RGBA', (300, 200), (0, 0, 0, 0))
    pair.alpha_composite(t.rotate(14, expand=True, resample=Image.BICUBIC), (0, 20))
    pair.alpha_composite(t.rotate(-6, expand=True, resample=Image.BICUBIC), (40, 40))
    return pair
PAIR = make_ticket()
PAIR_HAND = PAIR.resize((int(PAIR.width * .6), int(PAIR.height * .6)), Image.LANCZOS)
PAIR_TABLE = PAIR.resize((int(PAIR.width * .55), int(PAIR.height * .55)), Image.LANCZOS).rotate(-8, expand=True)

def chess_card(sub):
    im = Image.new('RGB', (W, H), (12, 10, 18)); d = ImageDraw.Draw(im)
    sq = 110; ox = (W - 8 * sq) // 2; oy = 300
    for r in range(8):
        for c in range(8):
            col = (205, 190, 160) if (r + c) % 2 == 0 else (70, 45, 35)
            d.rectangle((ox + c * sq, oy + r * sq, ox + (c + 1) * sq, oy + (r + 1) * sq), fill=col)
    # perspective tilt
    board = im.crop((0, oy, W, H))
    im.paste(board.transform(board.size, Image.QUAD, (ox - 400, 0, ox - 900, board.height, ox + 8 * sq + 900, board.height,
                                                     ox + 8 * sq + 400, 0), Image.BICUBIC), (0, oy))
    im = Image.blend(im, Image.new('RGB', (W, H), (10, 8, 16)), 0.35)
    d = ImageDraw.Draw(im)
    d.text((W // 2 - 360, 330), '♚', font=F_CHESS, fill=(240, 240, 240), stroke_width=6, stroke_fill=(0, 0, 0))
    d.text((W // 2 + 110, 330), '♛', font=F_CHESS, fill=(220, 40, 70), stroke_width=6, stroke_fill=(0, 0, 0))
    return im
CHESS = chess_card(None)

# ---------- helpers ----------
def outlined(d, xy, text, font, fill, stroke=6):
    d.text(xy, text, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))

NAME_COL = {'THEO': (255, 214, 70), 'AIDEN': (140, 210, 255), 'SERA': (255, 140, 180), 'NARRATOR': (200, 200, 200),
            'STUDENT A': (180, 255, 180), 'STUDENT B': (180, 255, 180),
            'JUNO': (170, 240, 200), 'KIT': (255, 170, 220), 'THE MATCHMAKER': (190, 130, 255)}

def subtitle(d, name, txt):
    nw = d.textlength(name + ':  ', font=F_NAME)
    lines, cur = [], ''
    for w in txt.split():
        trial = (cur + ' ' + w).strip()
        limit = 1700 - (nw if not lines else 0)
        if d.textlength(trial, font=F_LINE) > limit and cur: lines.append(cur); cur = w
        else: cur = trial
    lines.append(cur)
    y = H - 70 - 66 * len(lines)
    col = next((v for k, v in NAME_COL.items() if name.startswith(k)), (255, 255, 255))
    for i, ln in enumerate(lines):
        lw = d.textlength(ln, font=F_LINE) + (nw if i == 0 else 0)
        x = (W - lw) / 2
        if i == 0:
            outlined(d, (x, y), name + ':', F_NAME, col); x += nw
        outlined(d, (x, y + i * 66), ln, F_LINE, (255, 255, 255))

def blinker(base, blink, period=3.1, off=1.3):
    return lambda lt: blink if off < lt % period < off + 0.12 else base

def talker(open_, closed, blink=None):
    def f(lt):
        if blink and 1.5 < lt % 3.0 < 1.62: return blink
        return open_ if int(lt / 0.13) % 2 == 0 else closed
    return f

def lerp(a, b):
    return lambda p: a + (b - a) * p

const = lambda v: (lambda *_: v)
walkbob = lambda lt: -abs(math.sin(lt * 7)) * 10

# actor: (char, posefn(lt), xfn(p), mirror, scale, dyfn(lt)|None, tickets_in_hand)
def A(ch, pose, x, mirror=False, scale=1.2, bob=None, tix=False, back=0, rot=None):
    pf = pose if callable(pose) else const(pose)
    xf = x if callable(x) else const(x)
    return (ch, pf, xf, mirror, scale, bob, tix, back, rot)

FACE = lambda x: (x, H * 0.47)
shots = [
    # ----- COLD OPEN -----
    dict(d=1.2, bg='black'),
    dict(d=3.0, bg='school', cam=(1.0, 1.08, (W/2, H/2)), line=('NARRATOR', 'Halcrest Academy.'), fade_in=0.8),
    dict(d=4.4, bg='school', cam=(1.08, 1.2, (W/2, H/2)),
         line=('NARRATOR', "Where the country's brightest minds come to be molded into its future leaders.")),
    dict(d=3.2, bg='hall', actors=[A('stu3', 'neutral', 1250, True, 1.0, back=70), A('stu1', 'neutral', 760, False, 1.25),
                                   A('stu2', 'neutral', 1080, True, 1.25)],
         line=('STUDENT A', "Look, it's President Lune..."), cam=(1.35, 1.45, (900, H*0.5))),
    dict(d=3.8, bg='hall', actors=[A('stu1', 'neutral', 140, False, 1.0, back=70), A('stu3', 'neutral', 1640, True, 1.0, back=70),
                                   A('stu2', 'neutral', 1800, True, 1.0, back=70),
                                   A('aiden', 'neutral', lerp(330, 540), bob=walkbob), A('sera', 'neutral', lerp(1590, 1380), True, bob=walkbob)],
         line=('STUDENT B', "And Vice President Vale. They say those two can't stand each other."), cam=(1.0, 1.0, (W/2, H/2))),
    dict(d=2.4, bg='hall', actors=[A('aiden', blinker('neutral', 'blink', off=1.2), 560, bob=walkbob)], cam=(1.9, 2.1, FACE(560))),
    dict(d=2.4, bg='hall', actors=[A('sera', 'smile', 1360, True, bob=walkbob)], cam=(1.9, 2.1, FACE(1360))),
    dict(d=3.6, bg='hall', actors=[A('aiden', 'neutral', lerp(600, 1250), bob=lambda lt: -abs(math.sin(lt * 4)) * 10),
                                   A('sera', 'smile', lerp(1320, 670), True, bob=lambda lt: -abs(math.sin(lt * 4)) * 10)],
         cam=(1.15, 1.25, (W/2, H*0.5)), fx='heartbeat'),
    dict(d=2.6, bg='hall', actors=[A('aiden', 'neutral', 1250, True)], cam=(2.0, 2.15, FACE(1250)),
         line=('NARRATOR', 'Six months ago, these two fell in love.')),
    dict(d=2.8, bg='hall', actors=[A('sera', blinker('neutral', 'blink', off=1.6), 670)], cam=(2.0, 2.15, FACE(670)),
         line=('NARRATOR', 'Six months later, neither has said a word.')),
    dict(d=3.6, bg='hall', actors=[A('aiden', 'neutral', 600), A('sera', 'neutral', 1320, True)],
         cam=(1.05, 1.12, (W/2, H*0.5)), tint=(15, 10, 35, 0.55), line=('NARRATOR', "Because to them, love isn't a feeling. It's a game.")),
    dict(d=2.8, bg='hall', actors=[A('aiden', 'grin', 600), A('sera', 'smile', 1320, True)],
         cam=(1.12, 1.2, (W/2, H*0.5)), tint=(15, 10, 35, 0.55), line=('NARRATOR', 'And neither of them has ever lost.')),
    dict(d=4.2, bg='chess', fx='title'),
    # ----- ACT 1 -----
    dict(d=2.4, bg='council', act1=True, fade_in=0.4, actors=[A('kit', 'phone', 105, False, 1.0, back=85), A('juno', blinker('neutral', 'blink', off=0.6), 1320, True, 1.1, back=45), A('aiden', blinker('neutral', 'blink', off=1.0), 430),
                                                         A('sera', blinker('neutral', 'blink', off=1.7), 1000, True)]),
    dict(d=3.4, bg='council', fx='door', actors=[A('kit', 'phone', 105, False, 1.0, back=85), A('juno', blinker('neutral', 'blink', off=2.0), 1320, True, 1.1, back=45), A('aiden', lambda lt: 'shock' if lt < 0.9 else 'neutral', 430),
                                                 A('sera', lambda lt: 'bigeyes' if lt < 1.8 else 'neutral', 1000, True),
                                                 A('theo', talker('pointtalk', 'point'), lambda p: 1620 + max(0, 1 - p * 7.5) ** 2 * 800, True, tix=True)],
         line=('THEO', 'Guys! I won the raffle!')),
    dict(d=3.2, bg='council', actors=[A('sera', 'bigeyes', 1000, True), A('theo', talker('pointtalk', 'point', 'pointblink'), 1620, True, tix=True)],
         cam=(1.75, 1.85, FACE(1620)), line=('THEO', 'Two tickets to Starfall: A Love Story!')),
    dict(d=2.8, bg='council', actors=[A('kit', 'phone', 105, False, 1.0, back=85), A('juno', blinker('neutral', 'blink', off=0.6), 1320, True, 1.1, back=45), A('aiden', 'neutral', 430), A('sera', 'neutral', 1000, True),
                                      A('theo', talker('pointtalk', 'point', 'pointblink'), 1620, True)],
         table_tix=True, line=('THEO', "...But I've got a game Saturday.")),
    dict(d=2.0, bg='council', actors=[A('aiden', 'neutral', 430), A('sera', 'neutral', 1000, True)],
         table_tix=True, cam=(2.0, 2.3, (720, H*0.56)), line=('THEO', "Somebody take 'em.")),
    dict(d=1.8, bg='council', actors=[A('kit', 'phone', 105, False, 1.0, back=85), A('juno', 'neutral', 1320, True, 1.1, back=45), A('aiden', 'neutral', 430), A('sera', 'neutral', 1000, True), A('theo', 'neutral', 1620, True)],
         table_tix=True, cam=(1.0, 1.06, (W/2, H/2)), fx='freeze'),
    dict(d=3.4, bg='council', actors=[A('aiden', 'blink', 430)], cam=(1.9, 2.0, FACE(430)), tint=(15, 10, 50, 0.5),
         line=('AIDEN (thought)', 'Two tickets. A romance movie. Saturday night.'), sb=True),
    dict(d=2.2, bg='council', actors=[A('aiden', 'grin', 430)], cam=(2.1, 2.25, FACE(430)), tint=(15, 10, 50, 0.5),
         fx='impact', line=('AIDEN (thought)', 'This is it.'), sb=True),
    dict(d=4.2, bg='council', actors=[A('aiden', 'grin', 430)], cam=(1.6, 1.7, FACE(430)), tint=(15, 10, 50, 0.5),
         line=('AIDEN (thought)', "If Sera asks me to go, she's admitting she wants to be with me. Game over. I win."), sb=True),
    dict(d=3.6, bg='council', actors=[A('sera', blinker('neutral', 'blink', off=2.2), 1000, True)], cam=(1.9, 2.0, FACE(1000)),
         tint=(70, 10, 45, 0.45), line=('SERA (thought)', "If I take those, I'd have to invite someone."), sb=True),
    dict(d=3.4, bg='council', actors=[A('sera', 'blush', 1000, True)], cam=(2.1, 2.25, FACE(1000)), fx='impact',
         tint=(70, 10, 45, 0.45), line=('SERA (thought)', "If I invite him, he'll think I like him."), sb=True),
    dict(d=4.2, bg='council', actors=[A('sera', 'smile', 1000, True)], cam=(1.7, 1.8, FACE(1000)),
         tint=(70, 10, 45, 0.45), line=('SERA (thought)', "No. He will ask me. And I'll simply say, \"I suppose I'm free.\""), sb=True),
    dict(d=4.6, bg='chess', fx='rule', line=('NARRATOR', 'And so the game begins. Rule one: whoever asks first... loses.'), sb=True),
    dict(d=3.4, bg='council', actors=[A('sera', 'blink', 1000, True, bob=lambda lt: -abs(math.sin(lt * 9)) * 5)], cam=(1.85, 1.95, FACE(1000)),
         line=('SERA', "Romance movies are so predictable, aren't they?"), table_tix=True),
    dict(d=3.8, bg='council', actors=[A('aiden', talker('talk', 'neutral', 'blink'), 430)], cam=(1.85, 1.95, FACE(430)),
         line=('AIDEN', 'Agreed. Only people with nothing better to do go see those.')),
    dict(d=1.6, bg='council', actors=[A('sera', 'angry', 1000, True)], cam=(2.2, 2.3, FACE(1000)), fx='crack'),
    dict(d=3.8, bg='council', actors=[A('aiden', 'shock', 430)], cam=(1.9, 2.0, FACE(430)), tint=(15, 10, 50, 0.5), fx='impact',
         line=('AIDEN (thought)', "Wait. Why did I say that?! I just told her I don't want to go!"), sb='AIDEN -1   SERA 0'),
    dict(d=1.6, bg='council', actors=[A('kit', 'phone', 105, False, 1.0, back=85), A('juno', 'neutral', 1320, True, 1.1, back=45), A('aiden', 'facepalm', 430), A('sera', 'neutral', 1000, True), A('theo', 'neutral', 1620, True)],
         table_tix=True, fx='buzz', sb='AIDEN -1   SERA 0'),
    dict(d=3.8, bg='council', actors=[A('sera', 'smile', 1000, False, bob=lambda lt: -abs(math.sin(lt * 9)) * 5), A('juno', 'neutral', 1320, True, 1.1, back=45)],
         cam=(1.5, 1.55, (1160, H*0.45)), line=('SERA', "Juno, you like movies, don't you? Maybe you should take them."), sb='AIDEN -1   SERA 0'),
    dict(d=2.6, bg='council', actors=[A('juno', talker('talk', 'neutral', 'blink'), 1320, True, 1.1, back=45)], cam=(2.1, 2.15, (1320, H*0.43)),
         line=('JUNO', 'I hate fun, Lady Sera.'), sb='AIDEN -1   SERA 0'),
    dict(d=1.8, bg='council', actors=[A('sera', 'rage', 1000, True, 0.95)], cam=(1.7, 1.8, FACE(1000)), fx='impact',
         tint=(120, 0, 0, 0.25), line=('SERA (thought)', 'JUNO!'), sb='AIDEN -1   SERA 0'),
    dict(d=2.2, bg='council', actors=[A('kit', 'pose', 420, False, 1.0, back=85)], cam=(2.0, 2.1, (440, H*0.58)), sb='AIDEN -1   SERA 0'),
    dict(d=3.2, bg='council', actors=[A('juno', 'neutral', 1320, True, 1.1, back=45), A('theo', talker('pointtalk', 'point', 'pointblink'), 1620, True)],
         cam=(1.7, 1.8, FACE(1620)), line=('THEO', "Aiden, just take 'em, bro. Bring somebody!"), sb='AIDEN -1   SERA 0'),
    dict(d=2.8, bg='council', actors=[A('aiden', talker('talk', 'neutral'), 430)], cam=(1.85, 1.95, FACE(430)),
         line=('AIDEN', 'And who exactly would I bring?'), sb='AIDEN -1   SERA 0'),
    dict(d=1.1, bg='council', actors=[A('aiden', 'neutral', 430)], cam=(2.2, 2.25, FACE(430)), sb='AIDEN -1   SERA 0'),
    dict(d=1.1, bg='council', actors=[A('sera', 'neutral', 1000, True)], cam=(2.2, 2.25, FACE(1000)), sb='AIDEN -1   SERA 0'),
    dict(d=2.6, bg='council', actors=[A('aiden', 'blushtalk', 430), A('sera', 'blush', 1000, True)], table_tix=True,
         cam=(1.45, 1.55, (715, H*0.47)), fx='heartbeat', sb='AIDEN -1   SERA 0'),
    dict(d=4.6, bg='council', table_tix=True, cam=(1.0, 1.15, (720, H*0.55)), tint=(255, 110, 30, 0.28),
         line=('NARRATOR', 'Ninety minutes. Two geniuses. Zero moves.'), sb='AIDEN -1   SERA 0'),
]
ACT1_SHOTS = len(shots)

# =====================================================================
# ACT 2 -- The Matchmaker
# Pose gaps (no phone/lying/salute/leaning poses yet) are covered in code:
# phone chats are full-screen overlays, phone light is a screen-space glow.
# =====================================================================
from scipy.signal import butter, sosfilt
import random

def night(im, k=0.38, tint=(20, 30, 80), a=0.35):
    im = ImageEnhance.Brightness(im).enhance(k)
    return Image.blend(im, Image.new('RGB', (W, H), tint), a)

BG['aiden_room'] = night(bgload('bedroom_aiden', 0.6))
BG['sera_room'] = ImageEnhance.Brightness(bgload('bedroom_sera', 0.5)).enhance(0.75)
BG['hall_am'] = ImageEnhance.Brightness(BG['hall']).enhance(1.05)

def dark_room():
    im = Image.new('RGB', (W, H), (6, 5, 12)); d = ImageDraw.Draw(im)
    d.rectangle((0, 760, W, H), fill=(14, 11, 20))                      # desk edge
    d.line((0, 760, W, 760), fill=(28, 22, 40), width=3)
    # silhouette shoulders + head from behind, barely lit
    d.ellipse((760, 120, 1160, 560), fill=(13, 11, 20))
    d.polygon([(520, 900), (660, 560), (1260, 560), (1400, 900)], fill=(13, 11, 20))
    return im
DARK = dark_room()

def mini_phone(label, col, seen=False):
    p = Image.new('RGBA', (300, 560), (0, 0, 0, 0)); d = ImageDraw.Draw(p)
    d.rounded_rectangle((0, 0, 299, 559), 34, fill=(10, 10, 14))
    d.rounded_rectangle((12, 12, 287, 547), 26, fill=(228, 236, 255))
    d.rectangle((12, 40, 287, 96), fill=(40, 30, 70))
    d.text((30, 50), label, font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 28), fill='white')
    y = 120
    for i, w in enumerate((170, 210, 140, 200, 120, 180)):
        x = 30 if i % 2 else 287 - 20 - w
        d.rounded_rectangle((x, y, x + w, y + 44), 16, fill=(70, 120, 250) if i % 2 == 0 else col); y += 66
    if seen: d.text((200, 500), 'Seen', font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 30), fill=(90, 90, 110))
    return p
MINI_A = mini_phone('AIDEN V.', (190, 190, 200)).rotate(9, expand=True, resample=Image.BICUBIC)
MINI_S = mini_phone('SERA L.', (190, 190, 200)).rotate(-9, expand=True, resample=Image.BICUBIC)
MINI_A2 = mini_phone('AIDEN V.', (190, 190, 200), True).rotate(9, expand=True, resample=Image.BICUBIC)
MINI_S2 = mini_phone('SERA L.', (190, 190, 200), True).rotate(-9, expand=True, resample=Image.BICUBIC)

def hand(im, cx, cy, flip):
    d = ImageDraw.Draw(im); s = -1 if flip else 1
    d.ellipse((cx - 90, cy - 40, cx + 90, cy + 150), fill=(18, 14, 24))          # palm
    d.rounded_rectangle((cx + s * 40 - 26, cy - 120, cx + s * 40 + 26, cy + 20), 24, fill=(18, 14, 24))  # thumb

def matchmaker_scene(lt, seen=False):
    im = DARK.copy().convert('RGBA')
    fl = 0.9 + 0.1 * math.sin(lt * 23) * math.sin(lt * 7)
    glow = Image.new('L', (W, H), 0); g = ImageDraw.Draw(glow)
    g.ellipse((420, 380, 1500, 1200), fill=int(70 * fl))
    glow = glow.filter(ImageFilter.GaussianBlur(120))
    im = Image.composite(Image.new('RGBA', (W, H), (90, 110, 200, 255)), im, glow)
    im.alpha_composite(MINI_A2 if seen else MINI_A, (560, 520)); im.alpha_composite(MINI_S2 if seen else MINI_S, (1040, 520))
    hand(im, 640, 900, False); hand(im, 1300, 900, True)
    return im

# ---------- phone chat overlay ----------
F_CHAT = ImageFont.truetype(GF + 'Poppins-Medium.ttf', 32)
F_CHATB = ImageFont.truetype(GF + 'Poppins-Bold.ttf', 34)
F_SMALL = ImageFont.truetype(GF + 'Poppins-Medium.ttf', 24)
PX, PY, PW, PH = (W - 640) // 2, 30, 640, 1020

def wrap(d, txt, font, width):
    out, cur = [], ''
    for w in txt.split():
        trial = (cur + ' ' + w).strip()
        if d.textlength(trial, font=font) > width and cur: out.append(cur); cur = w
        else: cur = trial
    return out + [cur]

def avatar(d, cx, cy, r):
    d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(30, 20, 45), outline=(170, 120, 255), width=3)
    d.polygon([(cx - r * .75, cy - r * .2), (cx, cy - r * .05), (cx + r * .75, cy - r * .2), (cx + r * .6, cy + r * .3),
               (cx + r * .1, cy + r * .2), (cx, cy + r * .35), (cx - r * .1, cy + r * .2), (cx - r * .6, cy + r * .3)],
              fill=(235, 235, 245))
    d.ellipse((cx - r * .5, cy - r * .05, cx - r * .2, cy + r * .2), fill=(30, 20, 45))
    d.ellipse((cx + r * .2, cy - r * .05, cx + r * .5, cy + r * .2), fill=(30, 20, 45))

def chat_bg(canvas):
    canvas = canvas.filter(ImageFilter.GaussianBlur(10))
    return ImageEnhance.Brightness(canvas).enhance(0.45).convert('RGBA')

def draw_phone(canvas, px, events, ct, header='@TheMatchmaker', who=None):
    """events: ('send', text, t0, t1) typed then sent; ('dots', t0, t1); ('recv', text, t); ('seen', t).
    who=None draws the Matchmaker's masked avatar; otherwise an initial in a colored circle."""
    sh = Image.new('RGBA', (W, H), (0, 0, 0, 0)); ImageDraw.Draw(sh).rounded_rectangle(
        (px - 10, PY + 10, px + PW + 30, PY + PH + 30), 70, fill=(0, 0, 0, 160))
    canvas.alpha_composite(sh.filter(ImageFilter.GaussianBlur(25)))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((px, PY, px + PW, PY + PH), 64, fill=(12, 12, 16))
    x0, y0, x1, y1 = px + 18, PY + 18, px + PW - 18, PY + PH - 18
    d.rounded_rectangle((x0, y0, x1, y1), 50, fill=(244, 244, 250))
    # bubbles: lay out first, then scroll so the newest sits above the input bar
    items = []; bw = 400
    for ev in events:
        kind = ev[0]
        if kind == 'send' and ct >= ev[3]: items.append(('b', True, ev[1], ct - ev[3]))
        elif kind == 'recv' and ct >= ev[2]: items.append(('b', False, ev[1], ct - ev[2]))
        elif kind == 'dots' and ev[1] <= ct < ev[2]: items.append(('dots',))
        elif kind == 'seen' and ct >= ev[1]: items.append(('seen',))
    lay, y = [], 0
    for it in items:
        if it[0] == 'b':
            lines = wrap(d, it[2], F_CHAT, bw - 50); hh = 26 + 44 * len(lines)
            lay.append((it, y, lines, hh)); y += hh + 22
        elif it[0] == 'dots': lay.append((it, y, None, 66)); y += 86
        else: lay.append((it, y - 18, None, 30)); y += 22
    top, bottom = y0 + 180, y1 - 130
    off = top + min(0, (bottom - top) - y)
    for it, yy, lines, hh in lay:
        yy += off
        if yy < top - 400: continue
        if it[0] == 'dots':
            d.rounded_rectangle((x0 + 24, yy, x0 + 154, yy + 66), 30, fill=(222, 222, 232))
            for i in range(3):
                k = 0.5 + 0.5 * math.sin(ct * 9 - i * 0.9); c = int(150 - 70 * k)
                d.ellipse((x0 + 52 + i * 30 - 9, yy + 33 - 9 - 6 * k, x0 + 52 + i * 30 + 9, yy + 33 + 9 - 6 * k), fill=(c, c, c + 10))
        elif it[0] == 'seen':
            d.text((x1 - 100, yy), 'Seen', font=F_SMALL, fill=(130, 130, 145))
        else:
            _, mine, text, age = it
            ww = max(d.textlength(l, font=F_CHAT) for l in lines) + 48
            rise = int(30 * max(0, 1 - age / 0.18))
            bx = x1 - 24 - ww if mine else x0 + 24
            d.rounded_rectangle((bx, yy + rise, bx + ww, yy + rise + hh), 28, fill=(64, 120, 255) if mine else (226, 226, 236))
            for i, l in enumerate(lines):
                d.text((bx + 24, yy + rise + 12 + i * 44), l, font=F_CHAT, fill='white' if mine else (25, 25, 35))
    # header drawn after bubbles so scrolled ones slide under it
    d.rounded_rectangle((x0, y0, x1, y0 + 150), 50, fill=(36, 26, 62)); d.rectangle((x0, y0 + 100, x1, y0 + 160), fill=(36, 26, 62))
    d.rounded_rectangle((px + PW // 2 - 70, y0 + 12, px + PW // 2 + 70, y0 + 40), 14, fill=(12, 12, 16))   # notch
    if who is None: avatar(d, x0 + 70, y0 + 100, 36)
    else:
        d.ellipse((x0 + 34, y0 + 64, x0 + 106, y0 + 136), fill=who[1])
        d.text((x0 + 70, y0 + 100), who[0], font=F_CHATB, fill='white', anchor='mm')
    d.text((x0 + 125, y0 + 64), header, font=F_CHATB, fill='white')
    d.text((x0 + 127, y0 + 108), 'online', font=F_SMALL, fill=(120, 230, 140))
    # input bar + typing
    typed = ''
    for ev in events:
        if ev[0] == 'send' and ev[2] <= ct < ev[3]:
            n = int(len(ev[1]) * min(1, (ct - ev[2]) / max(0.05, ev[3] - ev[2] - 0.3)))
            typed = ev[1][:n]
    d.rectangle((x0, y1 - 125, x1, y1 - 60), fill=(244, 244, 250))
    d.rounded_rectangle((x0 + 20, y1 - 110, x1 - 110, y1 - 30), 40, fill='white', outline=(205, 205, 215), width=3)
    d.ellipse((x1 - 96, y1 - 108, x1 - 20, y1 - 32), fill=(64, 120, 255))
    d.polygon([(x1 - 74, y1 - 86), (x1 - 36, y1 - 70), (x1 - 74, y1 - 54), (x1 - 66, y1 - 70)], fill='white')
    if typed:
        tl = typed if d.textlength(typed, font=F_CHAT) < 420 else '…' + typed[-24:]
        d.text((x0 + 48, y1 - 92), tl + ('|' if int(ct * 3) % 2 == 0 else ''), font=F_CHAT, fill=(30, 30, 40))
    else:
        d.text((x0 + 48, y1 - 92), 'Message…', font=F_CHAT, fill=(160, 160, 170))
    return canvas

def chat_overlay(canvas, events, ct):
    return draw_phone(chat_bg(canvas), PX, events, ct).convert('RGB')

CHAT_A = [('send', 'Hypothetically. Two tickets. One girl. How do I make HER ask ME?', 0.4, 4.4),
          ('dots', 4.9, 7.0),
          ('recv', 'Easy. Let it "slip" that you\'re taking someone else.', 7.0),
          ('recv', 'Jealousy is the strongest piece on the board.', 8.4)]
CHAT_S = [('send', 'Asking for a friend. How does a girl get a boy to invite her somewhere without looking desperate?', 0.4, 5.2),
          ('dots', 5.7, 7.0),
          ('recv', 'Tell everyone you already have plans.', 7.0),
          ('recv', 'Boys hate losing.', 8.2)]

# ---------- screen-space effects ----------
def add_glow(img, x, y, r, col, k):
    yy, xx = np.ogrid[:H, :W]
    m = np.exp(-(((xx - x) ** 2 + (yy - y) ** 2) / (2 * r * r))) * k
    a = np.asarray(img).astype(np.float32)
    a += m[..., None] * np.array(col, np.float32)[None, None, :]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

def star(d, x, y, r, col):
    d.polygon([(x, y - r), (x + r * .22, y - r * .22), (x + r, y), (x + r * .22, y + r * .22),
               (x, y + r), (x - r * .22, y + r * .22), (x - r, y), (x - r * .22, y - r * .22)], fill=col)

def shatter(img, lt, cx, cy, seed=3, n=46):
    d = ImageDraw.Draw(img, 'RGBA'); rnd = random.Random(seed)
    if lt < 0.07: d.rectangle((0, 0, W, H), fill=(255, 255, 255, 200))
    for _ in range(n):
        ang = rnd.uniform(0, 6.283); sp = rnd.uniform(500, 1500); sz = rnd.uniform(18, 60); rot = rnd.uniform(-8, 8)
        x = cx + math.cos(ang) * sp * lt; y = cy + math.sin(ang) * sp * lt + 1400 * lt * lt
        a = int(230 * max(0, 1 - lt / 0.9))
        if a <= 0: continue
        th = rot * lt + ang
        pts = [(x + sz * math.cos(th + k * 2.2), y + sz * math.sin(th + k * 2.2) * 0.8) for k in range(3)]
        d.polygon(pts, fill=(200, 230, 255, a), outline=(255, 255, 255, a))

def bigtext(d, msg, col, y=H * 0.1, font=None):
    font = font or F_BIG
    outlined(d, ((W - d.textlength(msg, font=font)) / 2, y), msg, font, col, 10)

wobble = lambda lt: -abs(math.sin(lt * 9)) * 5
kick = lambda lt: -abs(math.sin(lt * 14)) * 9
TINT_A, TINT_S = (15, 10, 50, 0.5), (70, 10, 45, 0.45)
SB1, SB2 = 'AIDEN -1   SERA 0', 'AIDEN -2   SERA -1'
HF = lambda x: (x, H * 0.46)

act2 = [
    dict(d=2.6, bg='black', fx='card', card='THAT NIGHT...', act2=True, sfx=[(0.2, 'whoosh')]),
    # Aiden's room
    dict(d=3.8, bg='aiden_room', fade_in=0.5, actors=[A('aiden', 'blink', 960, scale=1.25)], cam=(1.6, 1.7, HF(960)),
         tint=TINT_A, glow=[(960, 900, 320, (60, 110, 255), 0.3)],
         line=('AIDEN (thought)', 'I have never lost a debate. I have never lost an exam.')),
    dict(d=3.0, bg='aiden_room', actors=[A('aiden', 'neutral', 960, scale=1.25)], cam=(2.0, 2.15, HF(960)),
         tint=TINT_A, glow=[(960, 900, 320, (60, 110, 255), 0.32)], fx='impact',
         line=('AIDEN (thought)', 'I refuse to lose to a movie ticket.'), sfx=[(0.0, 'thump')]),
    dict(d=5.6, bg='aiden_room', chat=CHAT_A, chat_off=0, sfx=[(0.4, 'typing', 3.6), (4.4, 'send')]),
    dict(d=1.6, bg='aiden_room', actors=[A('aiden', 'shock', 960, scale=1.25)], cam=(2.2, 2.3, HF(960)),
         glow=[(960, 900, 320, (60, 110, 255), 0.38)], sfx=[(1.3, 'ding')]),
    dict(d=5.2, bg='aiden_room', chat=CHAT_A, chat_off=5.0, sfx=[(2.0, 'ding'), (3.4, 'ding')]),
    dict(d=2.8, bg='aiden_room', actors=[A('aiden', 'grin', 960, scale=1.25)], cam=(2.2, 2.4, HF(960)),
         tint=(10, 0, 20, 0.6), glow=[(960, 1000, 260, (255, 120, 40), 0.9)], fx='impact',
         line=('AIDEN', '...Brilliant.'), sfx=[(0.0, 'sting')]),
    # Sera's room
    dict(d=3.2, bg='sera_room', fade_in=0.4, actors=[A('sera', 'blush', 960, scale=1.25, bob=kick)], cam=(1.45, 1.55, HF(960)),
         tint=TINT_S, line=('SERA (thought)', "Why won't he just ASK?!")),
    dict(d=10.2, bg='sera_room', chat=CHAT_S, chat_off=0,
         sfx=[(0.4, 'typing', 4.4), (5.2, 'send'), (7.0, 'ding'), (8.2, 'ding')]),
    dict(d=2.6, bg='sera_room', actors=[A('sera', 'bigeyes', 960, scale=1.25)], cam=(2.1, 2.25, HF(960)), fx='impact',
         sparkle=True, line=('SERA', 'Perfect.'), sfx=[(0.0, 'twinkle')]),
    # split screen
    dict(d=3.0, split=(dict(bg='aiden_room', actors=[A('aiden', 'grin', 960, scale=1.25)], cam=(1.5, 1.55, HF(960)),
                            glow=[(960, 900, 320, (60, 110, 255), 0.3)]),
                       dict(bg='sera_room', actors=[A('sera', 'smile', 960, True, scale=1.25)], cam=(1.5, 1.55, HF(960)))),
         line=('NARRATOR', 'Two geniuses. Two plans.')),
    dict(d=5.0, split=(dict(bg='aiden_room', actors=[A('aiden', 'grin', 960, scale=1.25)], cam=(1.55, 1.65, HF(960)),
                            glow=[(960, 900, 320, (60, 110, 255), 0.3)]),
                       dict(bg='sera_room', actors=[A('sera', 'smile', 960, True, scale=1.25)], cam=(1.55, 1.65, HF(960)))),
         line=('NARRATOR', "One teacher. And neither of them knows they're being coached by the same person.")),
    # the Matchmaker
    dict(d=3.2, bg='dark', cam=(1.0, 1.1, (W/2, H*0.6)), fade_in=0.6, sfx=[(0.0, 'drone', 6.6)], dark=True),
    dict(d=3.4, bg='dark', cam=(1.25, 1.4, (W/2, H*0.7)), glitch=True, line=('THE MATCHMAKER', "Let's play.")),
    # next morning, hallway
    dict(d=2.0, bg='hall', fx='card', card='NEXT MORNING', act2b=True, sfx=[(0.1, 'bell')]),
    dict(d=3.6, bg='hall_am', fade_in=0.3, actors=[A('aiden', talker('talk', 'talkclosed', 'blink'), 620), A('theo', 'neutral', 1240, True)],
         cam=(1.2, 1.25, (930, H*0.5)), line=('AIDEN', "Saturday? Oh, I'm probably taking someone to the movies."), sb=SB1),
    dict(d=2.6, bg='hall_am', actors=[A('aiden', lambda lt: 'grin' if lt > 1.1 else 'talk', 620), A('theo', 'neutral', 1240, True)],
         cam=(1.6, 1.7, HF(620)), line=('AIDEN', 'You know. Someone.'), sb=SB1),
    dict(d=1.6, bg='hall_am', actors=[A('theo', talker('pointtalk', 'point'), 1240, True)], cam=(1.8, 1.85, HF(1240)),
         line=('THEO', 'Who?'), sb=SB1),
    dict(d=1.9, bg='hall_am', actors=[A('aiden', 'grin', 620)], cam=(2.0, 2.1, HF(620)), line=('AIDEN', 'Someone.'), sb=SB1),
    dict(d=2.8, bg='hall_am', actors=[A('sera', 'bigeyes', 1780, True, 1.2)], cam=(1.0, 2.3, HF(1780), 0.25), tint=TINT_S,
         shatter=(0.3, 0.42, 0.4), line=('SERA (thought)', '...SOMEONE?!'), sb=SB1, sfx=[(0.0, 'zoom'), (0.3, 'shatter')]),
    dict(d=3.8, bg='hall_am', actors=[A('aiden', 'neutral', 520), A('juno', 'walk', lerp(1880, 1460), True, 1.15, bob=walkbob, back=30),
                                      A('sera', 'smile', lerp(1560, 1100), True, bob=walkbob)],
         cam=(1.1, 1.15, (W/2, H*0.5)), line=('SERA', "What a shame, Juno. I'm busy all Saturday."), sb=SB1),
    dict(d=3.6, bg='hall_am', actors=[A('juno', blinker('neutral', 'blink', off=1.0), 1460, True, 1.15, back=30),
                                      A('sera', 'smile', 1100, True, bob=wobble)],
         cam=(1.6, 1.65, (1260, H*0.47)), line=('SERA', 'I have plans with a very important person.'), sb=SB1),
    dict(d=2.0, bg='hall_am', actors=[A('juno', talker('talk', 'talkclosed'), 1460, True, 1.15, back=30)], cam=(2.0, 2.05, (1460, H*0.58)),
         line=('JUNO', '...You do?'), sb=SB1),
    dict(d=1.8, bg='hall_am', actors=[A('sera', 'angry', 1100, True, bob=wobble)], cam=(2.1, 2.2, HF(1100)), fx='impact',
         line=('SERA', 'I DO.'), sb=SB1, sfx=[(0.0, 'thump')]),
    dict(d=3.2, bg='hall_am', actors=[A('aiden', 'shock', 520)], cam=(2.2, 2.35, HF(520)), tint=TINT_A,
         shatter=(0.15, 0.48, 0.42), line=('AIDEN (thought)', 'A very important person?!'), sb=SB1, sfx=[(0.15, 'shatter', 1.4)]),
    dict(d=3.0, bg='hall_am', actors=[A('aiden', 'neutral', lerp(560, -250), True, bob=walkbob),
                                      A('sera', 'angry', lerp(1240, 2150), False, bob=walkbob)],
         cam=(1.0, 1.0, (W/2, H/2)), fx='buzz2', sb=SB2, sfx=[(0.5, 'buzzer')]),
    dict(d=2.0, bg='hall_am', actors=[A('kit', 'phone', 960, False, 1.25)], cam=(1.7, 1.8, (960, H*0.47)), gum=True,
         sb=SB2, sfx=[(1.65, 'pop')]),
    dict(d=3.2, bg='hall_am', actors=[A('kit', talker('talk', 'talkclosed', 'blink'), 960, False, 1.25)], cam=(1.75, 1.85, (960, H*0.47)),
         line=('KIT', "Best show at this school. And it's free."), sb=SB2),
    # corners
    dict(d=2.2, bg='hall_am', fade_in=0.25, actors=[A('sera', 'deadpan', 760), A('juno', talker('talk', 'talkclosed'), 1180, True, 1.15, back=30)],
         cam=(1.4, 1.45, (970, H*0.48)), line=('JUNO', "You don't have plans."), sb=SB2),
    dict(d=3.0, bg='hall_am', actors=[A('sera', 'smile', 760, bob=wobble), A('juno', blinker('neutral', 'blink', off=1.4), 1180, True, 1.15, back=30)],
         cam=(1.8, 1.9, HF(760)), line=('SERA', 'I will. Juno, get me those tickets.'), sb=SB2),
    dict(d=2.6, bg='hall_am', actors=[A('juno', talker('talk', 'talkclosed', 'blink'), 1180, True, 1.15, back=30)], cam=(2.0, 2.05, (1180, H*0.58)),
         line=('JUNO', '...You want me to steal them.'), sb=SB2),
    dict(d=1.9, bg='hall_am', actors=[A('sera', 'blink', 760, bob=wobble)], cam=(2.1, 2.2, HF(760)), line=('SERA', 'Borrow.'), sb=SB2),
    dict(d=3.2, bg='hall_am', fade_in=0.25, actors=[A('aiden', talker('talk', 'talkclosed', 'blink'), 760), A('theo', 'neutral', 1180, True)],
         cam=(1.4, 1.45, (970, H*0.48)), line=('AIDEN', 'Theo. Get those tickets back. Discreetly.'), sb=SB2),
    dict(d=2.4, bg='hall_am', actors=[A('theo', talker('pointtalk', 'point'), 1180, True)], cam=(1.8, 1.9, HF(1180)), fx='impact',
         shout='DISCREETLY!', line=('THEO', 'DISCREETLY! GOT IT!'), sb=SB2, sfx=[(0.0, 'thump')]),
    dict(d=3.0, bg='hall_am', actors=[A('aiden', 'facepalm', 760)], cam=(2.0, 2.1, HF(760)), sb=SB2, sfx=[(0.3, 'trombone')]),
]
shots += act2

# =====================================================================
# ACT 3 -- The Heist, plus the Stinger
# Stand-ins: Juno "crouch" = walk pose low and dark, Theo army crawl = neutral rotated flat,
# grabbing hands and the popcorn bucket are drawn, Juno's blush is drawn on.
# =====================================================================
BG['council_eve'] = Image.blend(ImageEnhance.Brightness(BG['council']).enhance(0.42), Image.new('RGB', (W, H), (40, 30, 80)), 0.3)
BG['council_mon'] = ImageEnhance.Color(BG['council']).enhance(0.85)

def make_popcorn():
    b = Image.new('RGBA', (200, 230), (0, 0, 0, 0)); d = ImageDraw.Draw(b)
    for i in range(14):                                     # empty bucket, a few kernels left on the rim
        x = 30 + i * 11; d.ellipse((x, 18 + (i % 3) * 6, x + 22, 40 + (i % 3) * 6), fill=(255, 246, 210), outline=(220, 190, 120))
    d.polygon([(10, 40), (190, 40), (160, 225), (40, 225)], fill='white', outline=(120, 20, 20))
    for k in range(5):
        xa, xb = 10 + k * 36, 28 + k * 36
        d.polygon([(xa, 40), (xb, 40), (xb - k * 2 + 6, 225), (xa - k * 2 + 16, 225)], fill=(220, 40, 50))
    d.rounded_rectangle((55, 100, 145, 150), 10, fill='white', outline=(120, 20, 20), width=3)
    d.text((100, 125), 'POP', font=ImageFont.truetype(GF + 'Poppins-Bold.ttf', 30), fill=(200, 30, 40), anchor='mm')
    return b.rotate(-10, expand=True, resample=Image.BICUBIC)
POPCORN = make_popcorn()

SKIN = (255, 226, 205)
def grab_hand(d, x, y, side, sleeve):
    """side=-1 reaches in from the left, +1 from the right; (x, y) is the fingertips."""
    s = side
    d.polygon([(x + s * 150, y - 70), (x + s * 1000, y - 170), (x + s * 1000, y + 150), (x + s * 150, y + 80)], fill=sleeve)
    d.rounded_rectangle((x + s * 160 - 40, y - 85, x + s * 160 + 40, y + 95), 18, fill=(245, 245, 245) if sleeve != (245, 245, 245) else (40, 40, 50))
    d.ellipse((x + s * 140 - 90, y - 75, x + s * 140 + 90, y + 85), fill=SKIN, outline=(150, 90, 70), width=4)
    for k in range(4):                                       # fingers over the tickets
        fy = y - 55 + k * 36
        a, b = sorted((x + s * 70, x + s * 10))
        d.rounded_rectangle((a, fy, b, fy + 30), 15, fill=SKIN, outline=(150, 90, 70), width=3)
    tx = x + s * 120
    d.rounded_rectangle((tx - 22, y - 120, tx + 22, y - 40), 20, fill=SKIN, outline=(150, 90, 70), width=3)  # thumb

def hands_scene(lt):
    reach = 1 - (1 - min(1, lt / 0.5)) ** 3
    im = ImageEnhance.Brightness(BG['council']).enhance(0.5).convert('RGBA')
    im = im.crop((540, 470, 1020, 740)).resize((W, H), Image.BILINEAR).convert('RGBA')
    big = PAIR.resize((PAIR.width * 3, PAIR.height * 3), Image.LANCZOS).rotate(-8, expand=True)
    im.alpha_composite(big, (W // 2 - big.width // 2, H // 2 - big.height // 2 + 40))
    im = im.convert('RGB')
    im = add_glow(im, W / 2, H / 2, 380, (255, 230, 160), 0.35)
    d = ImageDraw.Draw(im)
    grab_hand(d, W / 2 - 60 - (1 - reach) * 900, H / 2 + 40, -1, (24, 24, 30))       # Juno: black suit
    grab_hand(d, W / 2 + 60 + (1 - reach) * 900, H / 2 + 60, 1, (245, 245, 245))     # Theo: white shirt
    return im

def scoreboard_card(lt):
    im = Image.new('RGB', (W, H), (14, 12, 24)); d = ImageDraw.Draw(im)
    for x in range(0, W, 80): d.line((x, 0, x, H), fill=(22, 20, 36), width=2)
    d.rounded_rectangle((260, 120, W - 260, 900), 40, fill=(20, 18, 34), outline=(255, 214, 70), width=8)
    outlined(d, ((W - d.textlength('FINAL SCORE', font=F_MID)) / 2, 160), 'FINAL SCORE', F_MID, (255, 214, 70), 5)
    rows = [('AIDEN', '-2', (255, 90, 90)), ('SERA', '-1', (255, 90, 90)), ('THEO & JUNO', 'WIN', (255, 214, 70))]
    for i, (n, v, c) in enumerate(rows):
        k = min(1, max(0, (lt - 0.25 - i * 0.45) / 0.15))
        if k <= 0: continue
        y = 300 + i * 190
        if i == 2 and int(lt * 6) % 2: c = (255, 255, 255)
        outlined(d, (380, y), n, F_BIG, c, 8)
        outlined(d, (W - 380 - d.textlength(v, font=F_BIG), y), v, F_BIG, c, 8)
    if lt > 1.6:
        rnd = random.Random(int(lt * 10))
        for _ in range(40):
            x, y = rnd.uniform(300, W - 300), rnd.uniform(120, 900)
            d.rectangle((x, y, x + 12, y + 20), fill=rnd.choice([(255, 214, 70), (255, 120, 170), (120, 200, 255)]))
    return im

def dual_chat(lt, events_a, events_s):
    bg = chat_bg(matchmaker_scene(lt, True).convert('RGB'))
    bg = draw_phone(bg, 250, events_a, lt, 'Aiden V.', ('A', (60, 110, 200)))
    bg = draw_phone(bg, 1030, events_s, lt, 'Sera L.', ('S', (200, 60, 120)))
    return bg.convert('RGB')

def pawn_card(lt):
    im = CHESS.copy(); d = ImageDraw.Draw(im)
    k = min(1, lt / 0.45); y = -320 + (330 + 320) * k * k
    d.text((W // 2 - 140, y), '♟', font=F_CHESS, fill=(15, 15, 18), stroke_width=6, stroke_fill=(200, 200, 210))
    return im

FINAL_MSG = 'Next week is the school festival. Don\'t disappoint me.'
DUAL_A = [('recv', 'Hypothetically. Two tickets. One girl. How do I make HER ask ME?', -20),
          ('send', 'Easy. Let it "slip" that you\'re taking someone else.', -20, -19),
          ('send', 'Jealousy is the strongest piece on the board.', -19, -18), ('seen', -18),
          ('send', FINAL_MSG, 0.5, 3.6)]
DUAL_S = [('recv', 'Asking for a friend. How does a girl get a boy to invite her somewhere without looking desperate?', -20),
          ('send', 'Tell everyone you already have plans.', -20, -19),
          ('send', 'Boys hate losing.', -19, -18), ('seen', -18),
          ('send', FINAL_MSG, 4.0, 4.2)]

lying = lambda lt: 90                  # Theo flat on his stomach
crawl = lambda lt: -abs(math.sin(lt * 6)) * 8
sneak = lambda lt: -abs(math.sin(lt * 5)) * 6
TINT_J = (10, 40, 45, 0.45)
SB3 = 'AIDEN -2   SERA -1'

act3 = [
    dict(d=2.2, bg='black', fx='card', card='THAT EVENING...', act3=True, sfx=[(0.2, 'whoosh')]),
    dict(d=3.6, bg='council_eve', table_tix=True, cam=(1.0, 1.12, (740, H * 0.56)), fade_in=0.4,
         beam=True, sfx=[(0.0, 'tick', 3.6)]),
    dict(d=3.2, bg='council_eve', table_tix=True, beam=True, cam=(1.15, 1.15, (700, H * 0.55)),
         actors=[A('juno', 'walk', lerp(-150, 380), scale=1.0, bob=sneak, back=10)], sfx=[(0.0, 'creak')]),
    dict(d=3.4, bg='council_eve', table_tix=True, beam=True, cam=(1.15, 1.15, (1220, H * 0.55)),
         actors=[A('theo', 'neutral', lerp(2200, 1180), scale=1.0, bob=crawl, rot=lying)],
         shake_at=2.9, sfx=[(0.0, 'creak'), (2.9, 'thud')]),
    dict(d=2.4, bg='hands', freeze_at=0.55, sfx=[(0.55, 'orch')], heist_end_sting=True),
    dict(d=1.9, bg='council_eve', table_tix=False, cam=(1.45, 1.5, (960, H * 0.5)),
         actors=[A('juno', 'neutral', 760, scale=1.15, back=30), A('theo', talker('pointtalk', 'point'), 1180, True, tix=True)],
         line=('THEO', '...Juno?!')),
    dict(d=1.7, bg='council_eve', cam=(2.0, 2.05, (760, H * 0.58)),
         actors=[A('juno', talker('talk', 'talkclosed'), 760, scale=1.15, back=30)], line=('JUNO', 'Brooks.')),
    dict(d=2.1, bg='council_eve', cam=(1.9, 1.95, HF(1180)),
         actors=[A('theo', talker('pointtalk', 'point', 'pointblink'), 1180, True, tix=True)], line=('THEO', 'Did Sera send you?')),
    dict(d=2.4, bg='council_eve', cam=(2.0, 2.05, (760, H * 0.58)),
         actors=[A('juno', talker('talk', 'talkclosed', 'blink'), 760, scale=1.15, back=30)], line=('JUNO', '...Did Aiden send you?')),
    dict(d=2.2, bg='council_eve', cam=(1.45, 1.5, (960, H * 0.5)),
         actors=[A('juno', 'neutral', 760, scale=1.15, back=30), A('theo', 'point', 1180, True, tix=True)], sfx=[(0.3, 'crickets', 3.9)]),
    dict(d=1.8, bg='council_eve', cam=(1.5, 1.52, (960, H * 0.5)),
         actors=[A('juno', 'talk', 760, scale=1.15, back=30), A('theo', 'pointtalk', 1180, True, tix=True)], line=('THEO & JUNO', 'No.')),
    dict(d=2.4, bg='council_eve', cam=(2.1, 2.15, (760, H * 0.58)), tint=TINT_J,
         actors=[A('juno', 'blink', 760, scale=1.15, back=30)], line=('JUNO (thought)', 'Idiots. Both of them.')),
    dict(d=3.4, bg='council_eve', cam=(2.15, 2.2, (760, H * 0.58)), tint=TINT_J,
         actors=[A('juno', 'neutral', 760, scale=1.15, back=30)], line=('JUNO (thought)', "They'd rather start a war than say one sentence.")),
    dict(d=3.3, bg='council_eve', cam=(1.85, 1.95, HF(1180)), piano_in=True,
         actors=[A('theo', 'neutral', 1180, True, bob=wobble)], line=('THEO', 'Hey, uh... wanna just go? To the movie?')),
    dict(d=2.6, bg='council_eve', cam=(1.95, 2.0, HF(1180)),
         actors=[A('theo', 'lolly', 1180, True)], line=('THEO', 'Kinda feels like a waste otherwise.')),
    dict(d=3.6, bg='council_eve', cam=(2.1, 2.2, (760, H * 0.58)), blush=True,
         actors=[A('juno', talker('talkclosed', 'neutral'), 760, True, scale=1.15, back=30)],
         line=('JUNO', "...Fine. But I'm not sharing popcorn."), sfx=[(0.0, 'twinkle')]),
    dict(d=2.8, bg='council_eve', cam=(1.85, 1.95, HF(1180)),
         actors=[A('theo', talker('pointtalk', 'point', 'pointblink'), 1180, True)], line=('THEO', "Deal! Wait, don't you have a game?")),
    dict(d=2.4, bg='council_eve', cam=(2.1, 2.2, HF(1180)), fx='impact',
         actors=[A('theo', 'neutral', 1180, True)], line=('THEO', "...Oh no. I'll skip it.")),
    # Saturday: both waiting on a text that never comes
    dict(d=5.4, split=(dict(bg='aiden_room', actors=[A('aiden', blinker('neutral', 'blink', off=2.0), 960, scale=1.25)],
                            cam=(1.5, 1.6, HF(960)), glow=[(960, 900, 320, (60, 110, 255), 0.3)]),
                       dict(bg='sera_room', actors=[A('sera', blinker('neutral', 'blink', off=3.1), 960, True, scale=1.25)],
                            cam=(1.5, 1.6, HF(960)), glow=[(960, 900, 320, (60, 110, 255), 0.25)])),
         saturday=True, sfx=[(0.0, 'tick', 5.4, True)]),
    # Monday
    dict(d=1.8, bg='council_mon', fx='card', card='MONDAY', monday=True),
    dict(d=2.6, bg='council_mon', cam=(1.2, 1.3, (715, H * 0.5)), sb=SB3,
         actors=[A('aiden', talker('talk', 'talkclosed'), 430), A('sera', 'neutral', 1000, True)], line=('AIDEN', 'The tickets...')),
    dict(d=2.2, bg='council_mon', cam=(1.95, 2.05, HF(1000)), sb=SB3,
         actors=[A('sera', 'deadpan', 1000, True, bob=wobble)], line=('SERA', '...are gone.')),
    dict(d=3.0, bg='council_mon', cam=(1.45, 1.5, (715, H * 0.5)), sb=SB3,
         actors=[A('aiden', 'blink', 430, bob=lambda lt: min(1, lt / 0.8) * 10), A('sera', 'blink', 1000, True, bob=lambda lt: min(1, lt / 0.8) * 10)],
         sfx=[(0.3, 'sigh'), (0.42, 'sigh', 0.8)]),
    dict(d=3.6, bg='council_mon', fx='door', door=True, sb=SB3,
         actors=[A('aiden', 'neutral', 430), A('sera', 'neutral', 1000, True),
                 A('juno', 'walk', lerp(1950, 1360), True, 1.1, bob=walkbob, back=45),
                 A('theo', talker('pointtalk', 'point'), lambda p: 1620 + max(0, 1 - p * 5) ** 2 * 700, True, tix=POPCORN)],
         line=('THEO', 'Best movie EVER. Juno cried twice.'), sfx=[(0.0, 'thump')]),
    dict(d=1.8, bg='council_mon', cam=(2.0, 2.05, (1360, H * 0.58)), sb=SB3,
         actors=[A('juno', talker('talk', 'talkclosed'), 1360, True, 1.1, back=45)], line=('JUNO', 'I did not.')),
    dict(d=2.2, bg='council_mon', cam=(1.8, 1.85, HF(1620)), sb=SB3,
         actors=[A('theo', talker('pointtalk', 'point', 'pointblink'), 1620, True, tix=POPCORN)], line=('THEO', 'Three times, actually.')),
    dict(d=3.0, bg='council_mon', cam=(1.35, 1.45, (715, H * 0.5)), whiteout=True, shatter=(0.45, 0.5, 0.4), sb=SB3,
         actors=[A('aiden', 'shock', 430), A('sera', 'bigeyes', 1000, True)], sfx=[(0.0, 'scratch'), (0.45, 'shatter', 1.6)]),
    dict(d=3.4, bg='black', fx='board', sfx=[(0.25, 'fanfare'), (2.4, 'buzzer'), (3.0, 'buzzer')]),
    dict(d=3.6, bg='black', fx='board', board_t=3.4, line=('NARRATOR', "Today's result... both of them lose.")),
    # Stinger
    dict(d=3.4, bg='dark', seen=True, cam=(1.15, 1.3, (W / 2, H * 0.72)), fade_in=0.8, stinger=True,
         sfx=[(0.0, 'drone', 14.0), (0.6, 'typing', 2.2)]),
    dict(d=3.2, bg='dark', seen=True, cam=(1.3, 1.4, (W / 2, H * 0.72)), glitch=True, line=('THE MATCHMAKER', 'Round one goes to me.')),
    dict(d=6.4, bg='dualchat', sfx=[(0.5, 'typing', 3.0), (3.6, 'send'), (4.2, 'send')]),
    dict(d=3.0, bg='pawn', sfx=[(0.45, 'clack')], shake_at=0.45),
    dict(d=4.2, bg='black', fx='end', ending=True),
]
shots += act3

t = 0
for s in shots: s['t0'] = t; t += s['d']; s['t1'] = t
DUR = t
ACT1_T = next(s['t0'] for s in shots if s.get('act1'))
ACT2_T = next(s['t0'] for s in shots if s.get('act2'))
DARK_T = next(s['t0'] for s in shots if s.get('dark'))
MORNING_T = next(s['t0'] for s in shots if s.get('act2b'))
ACT3_T = next(s['t0'] for s in shots if s.get('act3'))
PIANO3_T = next(s['t0'] for s in shots if s.get('piano_in'))
MONDAY_T = next(s['t0'] for s in shots if s.get('monday'))
DOOR_T = next(s['t0'] for s in shots if s.get('door'))
STINGER_T = next(s['t0'] for s in shots if s.get('stinger'))
ENDING_T = next(s['t0'] for s in shots if s.get('ending'))
FREEZE_T = next(s['t0'] for s in shots if s.get('fx') == 'freeze')
RULE_T = next(s['t0'] for s in shots if s.get('fx') == 'rule')

FLOOR = H - 25

def scene(s, lt, t):
    """Everything except subtitles."""
    p = min(1, lt / s['d']); e = p * p * (3 - 2 * p)
    fx = s.get('fx')
    if s.get('split'):
        out = Image.new('RGB', (W, H))
        for i, sub in enumerate(s['split']):
            sub = dict(sub, d=s['d'])
            im = scene(sub, lt, t).crop((W // 4, 0, W // 4 + W // 2, H))
            out.paste(im, (i * W // 2, 0))
        ImageDraw.Draw(out).line((W // 2, 0, W // 2, H), fill='white', width=8)
        return out
    if s['bg'] == 'hands':
        canvas = hands_scene(lt)
        if lt >= s['freeze_at']: canvas = ImageEnhance.Color(hands_scene(s['freeze_at'])).enhance(0.25)
        return canvas
    if s['bg'] == 'dualchat':
        return dual_chat(lt, DUAL_A, DUAL_S)
    if s['bg'] == 'dark':
        canvas = matchmaker_scene(lt, s.get('seen', False))
    else:
        canvas = (CHESS if s['bg'] in ('chess', 'pawn') else BG[s['bg']]).convert('RGBA')
    if s.get('table_tix'):
        canvas.alpha_composite(PAIR_TABLE, (650, int(H * 0.50)))
    for ch, pf, xf, mirror, scale, bob, tix, back, rot in s.get('actors', []):
        sp = sprite(ch, pf(lt), scale, mirror)
        x = xf(e if ch != 'theo' else p); dy = bob(lt) if bob else 0
        if ch == 'theo' and fx != 'freeze' and not rot: dy += -abs(math.sin(lt * 9)) * 6
        if rot:                                        # lying / tilted: rotate, sit the bbox bottom on the floor
            im = sp['im'].rotate(rot(lt), expand=True, resample=Image.BICUBIC)
            canvas.alpha_composite(im, (int(x - im.width / 2), int(FLOOR - back - im.height + dy)))
            continue
        canvas.alpha_composite(sp['im'], (int(x - sp['a'][0]), int(FLOOR - back - sp['a'][1] + dy)))
        if tix and sp['hand']:
            hx = x - sp['a'][0] + sp['hand'][0]; hy = FLOOR - back - sp['a'][1] + sp['hand'][1] + dy
            prop = PAIR_HAND if tix is True else tix
            canvas.alpha_composite(prop, (int(hx - prop.width * 0.7), int(hy - prop.height * 0.55)))
    canvas = canvas.convert('RGB')
    if s.get('beam'):
        canvas = add_glow(canvas, 745, 600, 150, (255, 215, 140), 0.55)
    if s['bg'] == 'pawn':
        canvas = pawn_card(lt)
    if s.get('chat'):
        return chat_overlay(canvas, s['chat'], lt + s.get('chat_off', 0))
    cam = s.get('cam', (1.0, 1.0, (W/2, H/2)))
    z0, z1, (fxp, fyp) = cam[:3]
    if len(cam) > 3:                                   # fast ease over cam[3] seconds, then hold
        q = min(1, lt / cam[3]); ez = 1 - (1 - q) ** 3
    else:
        ez = e
    zoom = z0 + (z1 - z0) * ez
    if fx == 'impact' and lt < 0.15: zoom += 0.15 * (1 - lt / 0.15)
    if fx == 'heartbeat': zoom += 0.06 * max(0, math.sin(min(1, max(0, (lt - 1.5) / 0.4)) * math.pi))
    if fx in ('title', 'rule'): zoom = 1.0 + 0.06 * e
    if zoom != 1:
        cw, chh = W / zoom, H / zoom
        x0 = min(max(fxp - cw / 2, 0), W - cw); y0 = min(max(fyp - chh / 2, 0), H - chh)
        canvas = canvas.crop((int(x0), int(y0), int(x0 + cw), int(y0 + chh))).resize((W, H), Image.BILINEAR)
    shake = (fx == 'door' and lt < 0.4) or (fx == 'impact' and lt < 0.4)
    if s.get('shatter') and 0 <= lt - s['shatter'][0] < 0.4: shake = True
    if s.get('shake_at') is not None and 0 <= lt - s['shake_at'] < 0.4: shake = True
    if shake:
        amp = 16 * (1 - (lt % 0.4) / 0.4)
        canvas = canvas.transform((W, H), Image.AFFINE, (1, 0, int(amp * math.sin(t * 90)), 0, 1, int(amp * math.cos(t * 70))))
    if s.get('tint'):
        r, g, b, a = s['tint']; canvas = Image.blend(canvas, Image.new('RGB', (W, H), (r, g, b)), a)
    for gx, gy, gr, gc, gk in s.get('glow', []):
        canvas = add_glow(canvas, gx, gy, gr, gc, gk * (0.92 + 0.08 * math.sin(lt * 5)))
    if fx == 'freeze':
        canvas = ImageEnhance.Color(canvas).enhance(0.2)
    if s.get('whiteout') and lt > 0.45:
        canvas = Image.blend(ImageEnhance.Color(canvas).enhance(0.1), Image.new('RGB', (W, H), (225, 235, 255)), 0.35)
    if fx == 'board':
        canvas = scoreboard_card(lt + s.get('board_t', 0))
    d = ImageDraw.Draw(canvas)
    if s.get('blush'):
        for bx in (JUNO_BLUSH[0] - 95, JUNO_BLUSH[0] + 95):
            bl = Image.new('RGBA', (W, H), (0, 0, 0, 0))
            ImageDraw.Draw(bl).ellipse((bx - 55, JUNO_BLUSH[1] - 22, bx + 55, JUNO_BLUSH[1] + 22), fill=(255, 110, 140, 150))
            canvas = Image.alpha_composite(canvas.convert('RGBA'), bl.filter(ImageFilter.GaussianBlur(8))).convert('RGB')
        d = ImageDraw.Draw(canvas)
        for k in range(3):
            lx = JUNO_BLUSH[0] - 130 + k * 22
            d.line((lx, JUNO_BLUSH[1] - 14, lx + 14, JUNO_BLUSH[1] + 14), fill=(220, 60, 90), width=4)
    if s.get('saturday'):
        bigtext(d, 'SATURDAY, 7:00 PM', (255, 255, 255), H * 0.08)
    if s.get('sparkle'):
        rnd = random.Random(11)
        for i in range(9):
            sx, sy, ph = rnd.uniform(560, 1360), rnd.uniform(140, 700), rnd.uniform(0, 6.28)
            k = max(0, math.sin(lt * 6 + ph))
            if k > 0.05: star(d, sx, sy, 18 + 34 * k, (255, 250, 200))
    if s.get('gum'):
        gr = 6 + 46 * min(1, lt / 1.6)
        if lt < 1.65:
            d.ellipse((1000 - gr, 772 - gr, 1000 + gr, 772 + gr), fill=(255, 140, 190), outline=(200, 70, 130), width=4)
            d.ellipse((1000 - gr * .5, 772 - gr * .6, 1000 - gr * .2, 772 - gr * .3), fill=(255, 220, 235))
    if s.get('shatter'):
        st, sxf, syf = s['shatter']
        if lt >= st: shatter(canvas, lt - st, W * sxf, H * syf)
        d = ImageDraw.Draw(canvas)
    if s.get('sb') or fx == 'freeze':
        d.rounded_rectangle((40, 36, 560, 110), 14, fill=(15, 15, 25), outline=(255, 214, 70), width=4)
        sbt = s['sb'] if isinstance(s.get('sb'), str) else 'AIDEN 0   SERA 0'
        d.text((70, 48), sbt, font=F_SB, fill=(255, 110, 110) if '-' in sbt else 'white')
    if fx == 'crack':
        rnd = random.Random(7); cx0, cy0 = W * 0.62, H * 0.3
        k = min(1, lt / 0.15)
        for i in range(14):
            ang = rnd.uniform(0, 6.283); x, y = cx0, cy0
            for j in range(6):
                nx = x + math.cos(ang) * rnd.uniform(40, 110) * k; ny = y + math.sin(ang) * rnd.uniform(40, 110) * k
                d.line((x, y, nx, ny), fill=(255, 255, 255), width=5); x, y = nx, ny; ang += rnd.uniform(-0.6, 0.6)
    if fx == 'buzz':
        bigtext(d, 'AIDEN -1', (255, 70, 70), H * 0.12)
    if fx == 'buzz2' and lt > 0.5:
        bigtext(d, 'AIDEN -2   SERA -1', (255, 70, 70), H * 0.12)
    if s.get('shout') and lt < 1.4:
        sc = 1 + 0.25 * max(0, 1 - lt / 0.12)
        f = ImageFont.truetype(GF + 'Poppins-Bold.ttf', int(150 * sc))
        bigtext(d, s['shout'], (255, 214, 70), H * 0.08, f)
    if fx == 'freeze':
        bigtext(d, 'TWO TICKETS. ONE TABLE.', (255, 255, 255), H * 0.12)
    if fx == 'title':
        a = min(1, max(0, (lt - 0.6) / 0.8))
        col = tuple(int(255 * a) for _ in range(3))
        msg = 'MATE IN ONE'
        outlined(d, ((W - d.textlength(msg, font=F_BIG)) / 2, 90), msg, F_BIG, col, int(10 * a))
        sub = 'Episode 1: The First Move'
        if lt > 1.4: outlined(d, ((W - d.textlength(sub, font=F_MID)) / 2, 250), sub, F_MID, (255, 214, 70), 5)
    if fx == 'card':
        if s['bg'] != 'black':
            canvas = ImageEnhance.Brightness(canvas).enhance(0.45); d = ImageDraw.Draw(canvas)
        a = min(1, lt / 0.5) * min(1, (s['d'] - lt) / 0.4)
        outlined(d, ((W - d.textlength(s['card'], font=F_BIG)) / 2, H / 2 - 90), s['card'], F_BIG,
                 tuple(int(255 * a) for _ in range(3)), int(8 * a))
    if fx == 'end':
        msg = 'TO BE CONTINUED...'
        a = min(1, lt / 0.6)
        outlined(d, ((W - d.textlength(msg, font=F_BIG)) / 2, H / 2 - 90), msg, F_BIG, tuple(int(255 * a) for _ in range(3)), 8)
    if s.get('glitch') and int(lt * 30) % 9 in (0, 1):
        a = np.asarray(canvas).copy(); off = 14
        a[:, off:, 0] = a[:, :-off, 0]; a[:, :-off, 2] = a[:, off:, 2]
        canvas = Image.fromarray(a)
    if s.get('fade_in') and lt < s['fade_in']:
        canvas = Image.blend(Image.new('RGB', (W, H)), canvas, lt / s['fade_in'])
    return canvas

JUNO_BLUSH = (840, 592)

def frame(t):
    s = next((s for s in shots if s['t0'] <= t < s['t1']), shots[-1])
    lt = t - s['t0']
    canvas = scene(s, lt, t)
    if s.get('line'):
        d = ImageDraw.Draw(canvas)
        subtitle(d, *s['line'])
        if s.get('glitch') and int(lt * 30) % 9 in (0, 1):
            a = np.asarray(canvas).copy(); a[H - 220:, 10:, 0] = a[H - 220:, :-10, 0]; canvas = Image.fromarray(a)
    return canvas

# =====================================================================
# Audio: mixed in numpy, muxed as one WAV (no ffmpeg amix -- see skill)
# =====================================================================
SR = 48000

def decode(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ar', str(SR), '-ac', '2', '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()

def env_fade(n, fin, fout):
    e = np.ones(n, np.float32)
    a, b = int(fin * SR), int(fout * SR)
    if a: e[:a] = np.linspace(0, 1, a)
    if b: e[-b:] *= np.linspace(1, 0, b)
    return e

def place(mix, x, t, gain=1.0):
    i = int(t * SR); x = x[:max(0, len(mix) - i)]
    if x.ndim == 1: x = np.stack([x, x], 1)
    mix[i:i + len(x)] += x * gain

def music(mix, src, src_t, t0, t1, vol, fin=0.5, fout=1.5, volfn=None):
    n = int((t1 - t0) * SR); a = src[int(src_t * SR):]
    while len(a) < n: a = np.concatenate([a, src[int(7.2 * SR):]])
    a = a[:n] * env_fade(n, fin, fout)[:, None]
    g = np.full(n, vol, np.float32) if volfn is None else volfn(np.arange(n) / SR).astype(np.float32)
    place(mix, a * g[:, None], t0)

def tt(d): return np.arange(int(d * SR)) / SR
def bp(x, lo, hi): return sosfilt(butter(4, [lo, hi], 'bandpass', fs=SR, output='sos'), x)
def hp(x, f): return sosfilt(butter(4, f, 'highpass', fs=SR, output='sos'), x)
def lp(x, f): return sosfilt(butter(4, f, 'lowpass', fs=SR, output='sos'), x)
RNG = np.random.default_rng(5)

def sfx(name, arg=None):
    if name == 'typing':
        out = np.zeros(int(arg * SR)); t = 0.0
        while t < arg - 0.05:
            c = hp(RNG.standard_normal(int(0.012 * SR)), 2500) * np.exp(-tt(0.012) * 400)
            place_mono(out, c * RNG.uniform(0.25, 0.45), t); t += RNG.uniform(0.06, 0.14)
        return out
    if name == 'send' or name == 'whoosh' or name == 'zoom':
        d = 0.35 if name != 'zoom' else 0.25
        x = bp(RNG.standard_normal(int(d * SR)), 400, 3500) * np.sin(np.pi * tt(d) / d) ** 2
        return x * 0.35
    if name == 'ding':
        x = tt(0.6); return (np.sin(2 * np.pi * 2700 * x) + 0.5 * np.sin(2 * np.pi * 5400 * x)) * np.exp(-x * 7) * 0.18
    if name == 'twinkle':
        out = np.zeros(int(0.9 * SR))
        for i, f in enumerate((2093, 2637, 3136, 4186)):
            x = tt(0.4); place_mono(out, np.sin(2 * np.pi * f * x) * np.exp(-x * 10) * 0.12, i * 0.08)
        return out
    if name == 'shatter':
        k = arg or 1.0; out = np.zeros(int(1.4 * SR))
        n = hp(RNG.standard_normal(int(0.4 * SR)), 2000) * np.exp(-tt(0.4) * 12) * 0.5
        place_mono(out, n, 0)
        for _ in range(14):
            f = RNG.uniform(2500, 6500); x = tt(0.5)
            place_mono(out, np.sin(2 * np.pi * f * x) * np.exp(-x * RNG.uniform(8, 16)) * 0.08, RNG.uniform(0, 0.6))
        return out * k
    if name == 'buzzer':
        x = tt(0.7); sq = np.sign(np.sin(2 * np.pi * 110 * x)) + np.sign(np.sin(2 * np.pi * 116 * x))
        return lp(sq, 2000) * env_fade(len(x), 0.01, 0.08) * 0.12
    if name == 'trombone':
        out = np.zeros(int(2.6 * SR)); notes = [(233, 0.0, 0.42), (220, 0.45, 0.42), (208, 0.9, 0.42), (196, 1.35, 1.1)]
        for f, st, du in notes:
            x = tt(du); vib = 1 + (0.03 * np.sin(2 * np.pi * 6 * x) * (x > 0.25) if du > 1 else 0)
            ph = 2 * np.pi * np.cumsum(f * vib) / SR
            tone = sum(np.sin(ph * h) / h for h in range(1, 7))
            place_mono(out, lp(tone, 1800) * env_fade(len(x), 0.03, 0.12) * 0.16, st)
        return out
    if name == 'thump':
        x = tt(0.35); f = 85 * np.exp(-x * 3) + 50
        return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-x * 14) * 0.6
    if name == 'sting':
        x = tt(1.4); return sum(np.sin(2 * np.pi * f * x) for f in (110, 138.6, 164.8, 207.7)) * np.exp(-x * 2.5) * 0.08
    if name == 'drone':
        x = tt(arg); lfo = 0.6 + 0.4 * np.sin(2 * np.pi * 0.25 * x)
        y = (np.sin(2 * np.pi * 55 * x) + 0.6 * np.sin(2 * np.pi * 82.4 * x) + 0.3 * np.sin(2 * np.pi * 110.6 * x)) * lfo
        y += lp(RNG.standard_normal(len(x)), 300) * 0.4
        return y * env_fade(len(x), 1.0, 1.2) * 0.22
    if name == 'pop':
        x = tt(0.08); return bp(RNG.standard_normal(len(x)), 300, 3000) * np.exp(-x * 60) * 0.7
    if name == 'bell':
        out = np.zeros(int(1.8 * SR))
        for i, f in enumerate((660, 523, 587, 392)):
            x = tt(1.0); place_mono(out, (np.sin(2 * np.pi * f * x) + 0.3 * np.sin(2 * np.pi * f * 2.76 * x)) * np.exp(-x * 4) * 0.1, i * 0.32)
        return out
    if name == 'tick':
        out = np.zeros(int(arg * SR)); t, gap = 0.0, 0.5
        while t < arg - 0.05:
            x = tt(0.03); place_mono(out, bp(RNG.standard_normal(len(x)), 1500, 6000) * np.exp(-x * 220) * 0.5, t)
            t += gap
            if slowing[0]: gap *= 1.12
        return out
    if name == 'creak':
        x = tt(1.0); f = 180 + 70 * np.sin(2 * np.pi * 3 * x) + 40 * x
        y = np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * (0.6 + 0.4 * np.sin(2 * np.pi * 23 * x))
        return bp(y, 300, 2500) * env_fade(len(x), 0.05, 0.3) * 0.12
    if name == 'thud':
        x = tt(0.5); return (np.sin(2 * np.pi * np.cumsum(70 * np.exp(-x * 4) + 40) / SR) * np.exp(-x * 9)
                             + lp(RNG.standard_normal(len(x)), 400) * np.exp(-x * 20) * 0.6) * 0.7
    if name == 'orch':
        x = tt(1.8); ch = sum(np.sign(np.sin(2 * np.pi * f * x)) * 0.5 + np.sin(2 * np.pi * f * x) for f in (110, 130.8, 164.8, 220, 261.6))
        return lp(ch, 2500) * np.exp(-x * 2.2) * env_fade(len(x), 0.005, 0.2) * 0.06
    if name == 'crickets':
        out = np.zeros(int(arg * SR)); t = 0.0
        while t < arg - 0.3:
            for k in range(3):
                x = tt(0.04); place_mono(out, np.sin(2 * np.pi * 4600 * x) * np.sin(np.pi * x / 0.04) * 0.08, t + k * 0.06)
            t += RNG.uniform(0.45, 0.75)
        return out
    if name == 'sigh':
        x = tt(1.3); return bp(RNG.standard_normal(len(x)), 300, 1600) * np.sin(np.pi * x / 1.3) ** 2 * np.exp(-x) * 0.25 * (arg or 1)
    if name == 'scratch':
        x = tt(0.6); f = 900 + 1400 * np.sin(2 * np.pi * 2.6 * x)
        y = np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.3 + bp(RNG.standard_normal(len(x)), 800, 5000) * 0.5
        return y * env_fade(len(x), 0.01, 0.1) * 0.35
    if name == 'fanfare':
        out = np.zeros(int(2.2 * SR))
        for f, st, du in ((392, 0, 0.18), (392, 0.2, 0.18), (392, 0.4, 0.18), (523.3, 0.6, 1.2)):
            x = tt(du); tone = sum(np.sin(2 * np.pi * f * h * x) / h for h in range(1, 8))
            place_mono(out, lp(tone, 4000) * env_fade(len(x), 0.02, 0.1) * 0.12, st)
        for f in (659.3, 784):
            x = tt(1.2); place_mono(out, np.sin(2 * np.pi * f * x) * env_fade(len(x), 0.02, 0.3) * 0.05, 0.6)
        return out
    if name == 'clack':
        x = tt(0.25); return (bp(RNG.standard_normal(len(x)), 1500, 5000) * np.exp(-x * 80)
                              + np.sin(2 * np.pi * 820 * x) * np.exp(-x * 30) * 0.6) * 0.6
    raise KeyError(name)

slowing = [False]

def heist(dur, bpm=126):
    """Sneaky plucked bass ostinato in A minor with off-beat ticks (stand-in for spy music)."""
    e8 = 60 / bpm / 2
    bars = [[110, 0, 164.8, 0, 110, 130.8, 0, 164.8], [98, 0, 146.8, 0, 98, 123.5, 0, 146.8],
            [87.3, 0, 130.8, 0, 87.3, 110, 0, 130.8], [82.4, 0, 123.5, 0, 82.4, 103.8, 123.5, 164.8]]
    out = np.zeros(int(dur * SR) + SR); t, i = 0.0, 0
    while t < dur:
        f = bars[(i // 8) % 4][i % 8]
        if f:
            x = tt(0.35); tone = sum(np.sin(2 * np.pi * f * h * x) * np.exp(-x * (10 + 4 * h)) / h for h in range(1, 6))
            place_mono(out, tone * 0.32, t)
        if i % 2: place_mono(out, hp(RNG.standard_normal(int(0.02 * SR)), 6000) * np.exp(-tt(0.02) * 250) * 0.12, t)
        if i % 16 == 14:
            x = tt(0.2); place_mono(out, np.sin(2 * np.pi * 880 * x) * np.exp(-x * 25) * 0.08, t)
        t += e8; i += 1
    n = int(dur * SR); out = out[:n] * env_fade(n, 0.6, 0.25)
    return out.astype(np.float32)

def place_mono(out, x, t):
    i = int(t * SR); x = x[:max(0, len(out) - i)]; out[i:i + len(x)] += x

def build_audio(path):
    mix = np.zeros((int(DUR * SR) + SR, 2), np.float32)
    piano = decode(U + 'music/lonesome_journey_piano.mp3'); song = decode(U + 'music/comedy_song.mp3')
    # cold open: piano (as approved)
    music(mix, piano, 0.9, 0, ACT1_T, 0.7, fin=1.0, fout=2.0)
    # act 1: comedy song (leading 7.2 s of silence trimmed), dips under the thoughts
    fz, ru = FREEZE_T - ACT1_T, RULE_T - ACT1_T
    music(mix, song, 7.2, ACT1_T, ACT2_T, 0.55, fin=0.3, fout=2.5,
          volfn=lambda x: np.where((x >= fz) & (x < ru), 0.12, 0.55))
    # act 2 night: piano picks up where the cold open left off, drops out for the Matchmaker
    music(mix, piano, 0.9 + ACT1_T, ACT2_T, DARK_T + 0.6, 0.45, fin=1.5, fout=1.8)
    # next morning: comedy song returns
    music(mix, song, 7.2, MORNING_T, ACT3_T + 0.4, 0.5, fin=0.4, fout=1.2)
    # act 3: synthesized heist pluck until Theo asks Juno, then soft piano, silence on Monday
    place(mix, heist(PIANO3_T - ACT3_T), ACT3_T)
    music(mix, piano, 95.0, PIANO3_T, MONDAY_T + 0.5, 0.45, fin=1.2, fout=1.5)
    music(mix, song, 7.2, DOOR_T, STINGER_T + 0.5, 0.5, fin=0.2, fout=1.0)
    # ending theme
    music(mix, song, 7.2, ENDING_T, DUR, 0.6, fin=0.3, fout=2.2)
    for s in shots:
        for ev in s.get('sfx', []):
            off, name = ev[0], ev[1]
            slowing[0] = len(ev) > 3 and ev[3]
            place(mix, sfx(name, ev[2] if len(ev) > 2 else None).astype(np.float32), s['t0'] + off)
    peak = np.abs(mix).max()
    if peak > 0.98: mix *= 0.98 / peak
    import wave
    with wave.open(path, 'wb') as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((mix * 32767).astype(np.int16).tobytes())

def _render(i): return frame(i / FPS).tobytes()

if __name__ == '__main__':
    R = os.path.join(ROOT, 'renders')
    if len(sys.argv) > 1:
        for a in sys.argv[1:]: frame(float(a)).save(os.path.join(R, f'still_{a}.png'))
        print('ACT1', ACT1_T, 'ACT2', ACT2_T, 'ACT3', ACT3_T, 'STINGER', STINGER_T, 'DUR', DUR)
    else:
        wav = os.path.join(R, 'mix.wav'); build_audio(wav)
        out = os.path.join(R, 'Mate_in_One_Ep1.mp4')
        ff = subprocess.Popen(['ffmpeg', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
                               '-i', wav, '-map', '0:v', '-map', '1:a',
                               '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                               '-c:a', 'aac', '-b:a', '192k', '-shortest', out],
                              stdin=subprocess.PIPE, stderr=open(os.path.join(R, 'ffmpeg.log'), 'w'))
        from multiprocessing import Pool
        n = int(DUR * FPS)
        with Pool(os.cpu_count()) as pool:
            for i, buf in enumerate(pool.imap(_render, range(n), chunksize=8)):
                ff.stdin.write(buf)
                if i % 300 == 0: print(f'{i}/{n}', flush=True)
        ff.stdin.close(); ff.wait(); os.remove(wav); print('done', DUR, ff.returncode)
