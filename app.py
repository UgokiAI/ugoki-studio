'''
Ugoki Studio: 日本語の文から人の動きを作るデモ。

  python app.py                      # 起動するとブラウザが開きます（http://localhost:7860）
  python app.py --avatar my.vrm      # 自分の VRM キャラクターを追加
  python app.py --help
'''
import argparse
import os
import sys
import threading
import webbrowser


def main():
    ap = argparse.ArgumentParser(description='Ugoki Studio')
    ap.add_argument('--device', default='auto', help='auto（GPU があれば使う）、cpu、cuda、cuda:1 など')
    ap.add_argument('--threads', type=int, default=0, help='CPU のスレッド数（0: 自動）')
    ap.add_argument('--avatar', action='append', default=[], metavar='[名前=]FILE',
                    help='追加するキャラクター（.vrm / .glb）。何回でも指定できます')
    ap.add_argument('--no-samples', action='store_true', help='サンプルの VRM キャラクターを使わない')
    ap.add_argument('--weights', default=None, metavar='DIR',
                    help='モデルのフォルダ（指定しなければ Hugging Face からダウンロード）')
    ap.add_argument('--host', default='127.0.0.1', help='0.0.0.0 にするとほかの端末からも開けます')
    ap.add_argument('--port', type=int, default=7860)
    ap.add_argument('--no-browser', action='store_true', help='ブラウザを自動で開かない')
    a = ap.parse_args()

    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    import torch
    import uvicorn

    from ugoki.assets import avatar_specs, weights_dir
    from ugoki.avatar import MANNEQUIN, avatar_entry
    from ugoki.generator import Generator
    from ugoki.server import create_app

    if a.threads:
        torch.set_num_threads(a.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device == 'auto' else a.device
    specs = [MANNEQUIN] + a.avatar + ([] if a.no_samples else avatar_specs(a.weights))
    avatars = [avatar_entry(s) for s in specs]
    print(f'モデルを読み込んでいます（{device}）…', flush=True)
    app = create_app(Generator(weights_dir(a.weights), device), avatars)

    url = f'http://localhost:{a.port}'
    print(f'準備ができました: {url} （終了は Ctrl+C）', flush=True)
    has_display = sys.platform in ('win32', 'darwin') or os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY')
    if not a.no_browser and has_display:
        threading.Timer(1.0, webbrowser.open, [url]).start()
    uvicorn.run(app, host=a.host, port=a.port, log_level='warning')


if __name__ == '__main__':
    main()
