<p align="center"><img src="static/logo_wordmark.png" alt="Ugoki AI" width="360"></p>

# Ugoki Studio

日本語の文から、人の動き（3D モーション）を作るデモです。自分のパソコンで動かせます。GPU がなくても動きます。

- ブラウザで試す（インストール不要）: [Hugging Face Space](https://huggingface.co/spaces/KanameYOkoYAMA/ugoki-studio)
- ホームページ: https://ugokiai.github.io/ugokiai/

*A Japanese text-to-motion demo that runs locally, on CPU or GPU. For research and non-commercial use.*

## できること

- 「手を振りながら歩く」のような文から、最長 12 秒の動きを作る
- 下半身と上半身に別々の文を指定する
- 作った動きをつなげて、長い動きにする
- BVH ファイルとして保存する
- 自分の VRM キャラクターを動かす

## 動かし方

Python 3.10〜3.12 と、約 2 GB 以上の空き容量が必要です（GPU 版の PyTorch を入れる場合はさらに必要です）。

```bash
git clone https://github.com/UgokiAI/ugoki-studio.git
cd ugoki-studio
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

ブラウザが開かないときは http://localhost:7860 を開いてください。
初回だけ、モデル、サンプルキャラクター、日本語のテキストエンコーダーを Hugging Face からダウンロードします。
画面の 3D 表示用ライブラリ（three.js）はインターネットから読み込むので、2 回目以降もブラウザにはネット接続が必要です。

### GPU を使う

CUDA 版の PyTorch が入っていれば、自動で GPU を使います。
Windows では `pip install -r requirements.txt` の前に、[PyTorch の公式サイト](https://pytorch.org/get-started/locally/)の手順で CUDA 版を入れてください。

### オプション

| オプション | 内容 |
|---|---|
| `--avatar my.vrm` | 自分のキャラクター（`.vrm` / `.glb`）を追加。`--avatar 名前=my.vrm` で表示名も指定できます |
| `--no-samples` | サンプルの VRM キャラクターを使わない |
| `--device cpu` | GPU があっても CPU で動かす |
| `--threads 4` | CPU のスレッド数 |
| `--port 8000` | ポート番号を変える |
| `--host 0.0.0.0` | 同じネットワークのほかの端末からも開けるようにする（認証はありません） |

VRM は 0.x と 1.0 に対応しています。`upperChest` と `leftToes` / `rightToes` のボーンが必要です（VRoid Studio のモデルにはあります）。

同じシード値でも、PyTorch などのバージョンや、CPU か GPU かによって、できる動きは変わることがあります。

## ライセンス

| 対象 | ライセンス |
|---|---|
| コード | [MIT License](LICENSE) |
| モデルの重み（Hugging Face で配布） | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.ja)（**非商用のみ**） |
| マネキン `static/avatar/ual_mannequin.glb` | CC0（[Quaternius](https://www.patreon.com/quaternius)） |
| サンプルの VRM キャラクター | VRoid プロジェクト。各ファイルに書かれた利用条件に従ってください |

Ugoki AI の名前とロゴは、MIT License の対象に含みません。

## 謝辞

モデルとコードは [MoMask](https://github.com/EricGuo5513/momask-codes)（C. Guo et al., CVPR 2024）をもとにしています。
動きの表現は [272-dim Motion Representation](https://github.com/Li-xingXiao/272-dim-Motion-Representation)、
テキストエンコーダーは [modernbert-ja-310m](https://huggingface.co/sbintuitions/modernbert-ja-310m)（SB Intuitions）、
画面の表示は [three.js](https://threejs.org/) と [three-vrm](https://github.com/pixiv/three-vrm) を使っています。

学習には [MotionHub](https://huggingface.co/datasets/ZeyuLing/MotionHub) と、そこに含まれる MotionGV（MotionMillion）、NTU RGB+D 120、HumanML3D、AMASS、HumanAct12、PerMo、GRAB、EgoBody、Human3.6M を使いました。
データを作り、公開してくださったみなさんに感謝します。論文の一覧は[ホームページ](https://ugokiai.github.io/ugokiai/)にあります。
