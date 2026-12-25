'''
The web server behind the page. It keeps no state: generated motions go to the browser together with their token ids,
the clip library lives in the browser, and joining clips sends the token ids back.
'''
import base64
import os
import threading

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import motion
from .avatar import STATIC, rest_skeleton

LIMITS = dict(text_chars=200, seconds=(1.0, 12.0), samples=4, time_steps=(1, 30), cond_scale=(0.0, 10.0),
              temperature=(0.1, 2.0), topkr=(0.0, 0.99), clips=10, total_seconds=60.0, k=(0, 10), gap=(0, 30),
              ctx=(0, 40))

VQ_TAG = '1171a1570c'  # id of the motion tokenizer: clips saved with another one cannot be used


def clamp(v, lo_hi):
    return max(lo_hi[0], min(lo_hi[1], v))


def b64(a, dtype):
    return base64.b64encode(np.ascontiguousarray(a, dtype=dtype).tobytes()).decode()


class Params(BaseModel):
    seed: int = 0
    cond_scale: float = 4.0
    res_cond_scale: float = 5.0
    time_steps: int = 18
    temperature: float = 1.0
    topkr: float = 0.9

    def clamped(self):
        L = LIMITS
        return (int(self.seed) % 2 ** 31, clamp(self.cond_scale, L['cond_scale']),
                clamp(self.res_cond_scale, L['cond_scale']), int(clamp(self.time_steps, L['time_steps'])),
                clamp(self.temperature, L['temperature']), clamp(self.topkr, L['topkr']))


class GenReq(Params):
    text: str
    upper: str = ''  # upper-body text (optional): `text` then drives the legs and the path
    seconds: float = 4.0
    n: int = 1


class Clip(BaseModel):
    tokens: str  # base64 int16 (N, 6)
    vq: str = ''
    name: str = ''


class ComposeReq(Params):
    clips: list[Clip]
    methods: list = ['inpaint']
    transition_texts: list = []
    seeds: list = []
    k: int = 2
    gap: int = 2
    ctx: int = 20


def create_app(gen, avatars, max_queue=8):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.mount('/static', StaticFiles(directory=STATIC), name='static')
    label = 'v2'
    lock, wlock, waiting = threading.Lock(), threading.Lock(), [0]

    class Busy:
        '''one generation at a time; at most max_queue requests wait'''
        def __enter__(self):
            with wlock:
                if waiting[0] >= max_queue:
                    raise HTTPException(503, '混み合っています。少し待ってからもう一度お試しください。')
                waiting[0] += 1
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()
            with wlock:
                waiting[0] -= 1

    def result(k, seed, x, ids, **kw):
        quat, root = motion.to_rotations(x)
        return dict(model=label, vq=VQ_TAG, sample=k, seed=seed, frames=len(x), fps=motion.FPS,
                    quat=b64(quat, np.float32), root=b64(root, np.float32), tokens=b64(ids, np.int16), **kw)

    def decode_clip(c):
        try:
            raw = base64.b64decode(c.tokens, validate=True)
        except ValueError:
            raise HTTPException(400, 'bad clip tokens')
        if len(raw) == 0 or len(raw) % (2 * gen.num_quantizers):
            raise HTTPException(400, 'bad clip tokens')
        ids = np.frombuffer(raw, dtype=np.int16).astype(np.int64).reshape(-1, gen.num_quantizers)
        if ids.min() < 0 or ids.max() >= gen.num_tokens or len(ids) > motion.MAX_FRAMES // gen.unit:
            raise HTTPException(400, 'bad clip tokens')
        if c.vq and c.vq != VQ_TAG:
            raise HTTPException(400, f'クリップ「{c.name}」は別のバージョンのモデルで作られています')
        return ids

    @app.get('/')
    def index():
        return FileResponse(os.path.join(STATIC, 'index.html'))

    @app.get('/api/config')
    def config():
        return dict(models=[dict(label=label, unit=gen.unit, width=gen.num_quantizers)], default_model=label,
                    limits=LIMITS, product='Ugoki Studio', version=gen.version, fps=motion.FPS,
                    avatars=[dict(type=e['kind'], url=f'/avatar/{i}', label=e['label'], credit=e['credit'],
                                  logos=e['logos']) for i, e in enumerate(avatars)])

    @app.get('/avatar/{i}')
    def avatar_file(i: int):
        if not 0 <= i < len(avatars):
            raise HTTPException(404, 'no such avatar')
        return FileResponse(avatars[i]['path'], media_type='model/gltf-binary')

    @app.get('/api/asset')
    def asset():
        return rest_skeleton()

    @app.post('/api/generate')
    def generate(r: GenReq):
        text, upper = r.text.strip(), r.upper.strip()
        if not text:
            raise HTTPException(400, 'テキストが空です')
        if max(len(text), len(upper)) > LIMITS['text_chars']:
            raise HTTPException(400, f'テキストは{LIMITS["text_chars"]}文字までです')
        n_frames = int(round(clamp(r.seconds, LIMITS['seconds']) * motion.FPS / 4)) * 4
        n_frames = max(16, min(motion.MAX_FRAMES, n_frames))
        n = int(clamp(r.n, (1, LIMITS['samples'])))
        params = r.clamped()
        with Busy():
            if upper:
                motions, ids = gen.generate_spliced(text, upper, n, n_frames, *params)
            else:
                motions, ids = gen.generate(text, n, n_frames, *params)
        return dict(text=text, frames=n_frames, results=[result(k, params[0], x, ids[k]) for k, x in enumerate(motions)])

    @app.post('/api/compose')
    def compose(r: ComposeReq):
        if not r.clips:
            raise HTTPException(400, 'クリップがありません')
        if len(r.clips) > LIMITS['clips']:
            raise HTTPException(400, f'クリップは{LIMITS["clips"]}個までです')
        clips = [decode_clip(c) for c in r.clips]
        k, gap, ctx = (int(clamp(getattr(r, x), LIMITS[x])) for x in ('k', 'gap', 'ctx'))
        n_bound = len(clips) - 1
        if (sum(len(c) for c in clips) + gap * n_bound) * gen.unit > LIMITS['total_seconds'] * motion.FPS:
            raise HTTPException(400, f'連結後の長さは{LIMITS["total_seconds"]:.0f}秒までです')
        ids = np.concatenate(clips)
        bounds = [int(b) for b in np.cumsum([len(c) for c in clips])[:-1]]
        tt = list(r.transition_texts) + [''] * n_bound
        texts = [str(tt[i] or '').strip()[:LIMITS['text_chars']] for i in range(n_bound)]
        seed, *params = r.clamped()
        seeds = [int(r.seeds[i]) % 2 ** 31 if i < len(r.seeds) and r.seeds[i] is not None else seed + i
                 for i in range(n_bound)]
        out = []
        with Busy():
            if 'decode' in r.methods or not bounds:
                x = gen.decode(ids[None])[0]
                out.append(result(0, seed, x, ids, bounds=[b * gen.unit for b in bounds], kind='decode'))
            if 'inpaint' in r.methods and bounds:
                if k == 0 and gap == 0:
                    raise HTTPException(400, 'K と GAP が両方 0 です')
                new, nb, spans = gen.join(ids, bounds, texts, seeds, k, gap, ctx, *params)
                x = gen.decode(new[None])[0]
                out.append(result(0, seed, x, new, bounds=[b * gen.unit for b in nb],
                                  spans=[[s * gen.unit, e * gen.unit] for s, e in spans], kind='inpaint'))
        return dict(text=' + '.join((c.name or 'clip') for c in r.clips), frames=max(o['frames'] for o in out),
                    results=out, transition_texts=texts, seeds=seeds)

    return app
