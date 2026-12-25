'''
Characters shown in the page: .glb or .vrm files, retargeted in the browser (static/index.html).

.vrm : VRM 0.x or 1.0. Needs the optional humanoid bones upperChest and leftToes / rightToes (VRoid models have them).
.glb : a skinned character in a T-pose, y up, facing +z, with bones named like the Unreal mannequin (pelvis, thigh_l,
       calf_l, foot_l, ball_l, spine_01..03, neck_01, Head, clavicle_l, upperarm_l, lowerarm_l, hand_l, ... and _r).
'''
import json
import os
import struct

STATIC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'static')
MANNEQUIN = os.path.join(STATIC, 'avatar', 'ual_mannequin.glb')


def rest_skeleton():
    '''rest pose of the 22 joints of the generated motions: joints, parents, pelvis_height'''
    with open(os.path.join(STATIC, 'avatar', 'rest_skeleton.json'), encoding='utf-8') as f:
        d = json.load(f)
    return dict(joints=d['joints'], parents=d['parents'], pelvis_height=float(d['pelvis_height']))


def vrm_meta(path):
    '''(title, author) written in a VRM file'''
    try:
        with open(path, 'rb') as f:
            n = struct.unpack('<I', f.read(20)[12:16])[0]
            ext = json.loads(f.read(n)).get('extensions', {})
    except (OSError, ValueError, struct.error):
        return None, None
    if 'VRMC_vrm' in ext:
        m = ext['VRMC_vrm'].get('meta', {})
        return m.get('name'), ', '.join(m.get('authors') or [])
    m = ext.get('VRM', {}).get('meta', {})
    return m.get('title'), m.get('author')


def avatar_entry(spec):
    '''"path" or "LABEL=path" -> dict(kind, path, label, credit, logos)'''
    label, path = None, spec
    if '=' in spec and not os.path.exists(spec):
        label, path = spec.split('=', 1)
    if not path.lower().endswith(('.glb', '.vrm')):
        raise SystemExit(f'キャラクターは .vrm か .glb を指定してください: {path}')
    if not os.path.exists(path):
        raise SystemExit(f'キャラクターのファイルがありません: {path}')
    kind = path.lower().rsplit('.', 1)[1]
    default = os.path.abspath(path) == MANNEQUIN
    name = os.path.splitext(os.path.basename(path))[0]
    credit = None
    if default:
        name, credit = 'マネキン', 'Universal Animation Library（Quaternius、CC0）'
    elif kind == 'vrm':
        title, author = vrm_meta(path)
        name = title or name
        credit = name + (f'（{author}）' if author else '')
    return dict(kind=kind, path=path, label=(label or '').strip() or name, credit=credit or label or name, logos=default)
