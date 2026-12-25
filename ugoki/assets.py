'''The model weights and the VRM characters, downloaded from Hugging Face on the first start and cached there.'''
import os

REPO = os.environ.get('UGOKI_WEIGHTS_REPO', 'KanameYOkoYAMA/ugoki-studio')
REVISION = os.environ.get('UGOKI_WEIGHTS_REVISION', 'v2.1')
WEIGHTS = ['config.json', 'vq.safetensors', 'mask_transformer.safetensors', 'residual_transformer.safetensors']
# file -> label in the page (None: the title written in the file)
AVATARS = {'avatars/AvatarSample_A.vrm': None, 'avatars/AvatarSample_B.vrm': None,
           'avatars/Sendagaya_Shino.vrm': '千駄ヶ谷篠', 'avatars/Vita.vrm': None}


def _fetch(patterns):
    from huggingface_hub import snapshot_download
    try:  # everything already there: no network needed
        path = snapshot_download(REPO, revision=REVISION, allow_patterns=patterns, local_files_only=True)
        if all(os.path.exists(os.path.join(path, p)) for p in patterns):
            return path
    except Exception:
        pass
    print(f'https://huggingface.co/{REPO} からダウンロードしています（初回だけ）…', flush=True)
    return snapshot_download(REPO, revision=REVISION, allow_patterns=patterns)


def weights_dir(local=None):
    return local or _fetch(WEIGHTS)


def avatar_specs(local=None):
    '''the sample characters as "LABEL=path" / "path"; none if they cannot be downloaded'''
    try:
        root = local or _fetch(list(AVATARS))
    except Exception as e:
        print(f'VRM キャラクターをダウンロードできませんでした（マネキンだけで続けます）: {e}')
        return []
    out = []
    for f, label in AVATARS.items():
        p = os.path.join(root, *f.split('/'))
        if os.path.exists(p):
            out.append(f'{label}={p}' if label else p)
    return out
