[English](README.md) | **日本語**

# mojiokoshi

[faster-whisper](https://github.com/SYSTRAN/faster-whisper) によるローカル実行の動画・音声文字起こしツール。
オプションで [pyannote.audio](https://github.com/pyannote/pyannote-audio) による話者判別にも対応します。

Gradio による Web UI とコマンドラインの両方から利用できます。
音声データは端末の外に出ません(完全ローカル処理)。

## 主な機能

- 複数ファイルを一括アップロードして順次処理
- Web UI 上でセグメント単位のストリーミング表示
- 話者判別(`SPEAKER_00`, `SPEAKER_01`, ...)をオプションで利用可能
- 1ファイルにつき 3形式を出力(プレーンテキスト / タイムスタンプ付き / SRT)
- 英語・日本語の UI 切替(ヘッダー右上のトグル)
- システム依存は FFmpeg のみ、それ以外はすべて Python

## 必要環境

- Python 3.9 以上
- [FFmpeg](https://ffmpeg.org/) が `PATH` に存在すること

```bash
# macOS
brew install ffmpeg

# Debian / Ubuntu
sudo apt install ffmpeg
```

## セットアップ

```bash
git clone https://github.com/sakaidon/local-transcribe.git
cd local-transcribe

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

初回実行時に Whisper モデルが自動ダウンロードされます
(`tiny` ≈ 75 MB, `large-v3` ≈ 3 GB)。`~/.cache/huggingface/hub` にキャッシュされます。

### 設定 (`.env`)

話者判別を有効にしたい場合や、ホスト・ポートを変更したい場合は、テンプレートをコピーして編集してください:

```bash
cp .env.sample .env
```

`.env` の内容は `app.py` 起動時に自動で読み込まれます。
シェルの環境変数の方が優先されるので、`export` で渡しても構いません。

## 使い方

### Web UI

```bash
python app.py
```

ブラウザで http://127.0.0.1:7861 が開きます。
ファイルをドロップ → モデル・言語を選択 → **文字起こし開始** をクリックしてください。
ヘッダー右上の **EN / JP** トグルで UI 言語を切り替えられます。

環境変数:

| 変数        | デフォルト   | 説明                                   |
| ----------- | ------------ | -------------------------------------- |
| `PORT`      | `7861`       | Gradio サーバーのポート               |
| `HOST`      | `127.0.0.1`  | バインドアドレス(LAN 公開なら `0.0.0.0`) |
| `HF_TOKEN`  | _(未設定)_   | 話者判別用の HuggingFace トークン     |

### コマンドライン

```bash
python transcribe.py path/to/video.mp4
python transcribe.py clip1.mp4 clip2.mp4 -m medium -l ja
python transcribe.py meeting.m4a --diarize --num-speakers 3
```

オプション:

| フラグ                     | 説明                                                             | デフォルト   |
| -------------------------- | ---------------------------------------------------------------- | ------------ |
| `-o`, `--output-dir DIR`   | 出力先ディレクトリ                                               | `outputs`    |
| `-m`, `--model NAME`       | `tiny` / `base` / `small` / `medium` / `large-v3`                | `small`      |
| `-l`, `--language CODE`    | ISO 言語コード(例: `ja`, `en`)、空文字で自動判定                | `ja`         |
| `--diarize`                | 話者判別を有効化(`HF_TOKEN` が必要)                            | 無効         |
| `--num-speakers N`         | 話者数を固定(未指定なら自動判定)                              | 自動         |

## 話者判別(オプション)

話者判別には
[`pyannote/speaker-diarization-3.1`](https://hf.co/pyannote/speaker-diarization-3.1)
を使用します。モデル自体は無料かつローカルで動作し、
HuggingFace はライセンス同意の確認にのみ使われます。

1. HuggingFace アカウントを作成: https://huggingface.co/join
2. 2つのモデルのライセンスに同意(同じアカウントで):
   - https://hf.co/pyannote/speaker-diarization-3.1
   - https://hf.co/pyannote/segmentation-3.0
3. アクセストークンを発行: https://hf.co/settings/tokens
4. `.env`(`.env.sample` からコピー)にトークンを記述して `app.py` を再起動:

   ```env
   HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxx"
   ```

`HF_TOKEN` が設定されていると、Web UI のチェックボックスが有効になります。

## 出力ファイル

各入力ファイルに対し、`outputs/` 配下に以下が生成されます:

| ファイル                   | 内容                                                |
| -------------------------- | --------------------------------------------------- |
| `<名前>.wav`               | 入力から抽出した音声(16 kHz モノラル)             |
| `<名前>.txt`               | プレーンテキスト(話者判別ありなら話者ごとにまとめ) |
| `<名前>.timestamped.txt`   | `[MM:SS] [SPEAKER_00] テキスト` 形式              |
| `<名前>.srt`               | SubRip 形式の字幕ファイル                          |

## モデル比較

| モデル      | サイズ  | 相対速度    | 精度       |
| ----------- | ------- | ----------- | ---------- |
| `tiny`      | 約75MB  | 最速        | 低         |
| `base`      | 約140MB | 速い        | 普通       |
| `small`     | 約460MB | バランス    | 良好       |
| `medium`    | 約1.5GB | 遅い        | 高         |
| `large-v3`  | 約3GB   | 最も遅い    | 最高       |

## ディレクトリ構成

```
local-transcribe/
├── app.py              # Gradio Web UI
├── transcribe.py       # コアライブラリ兼 CLI
├── requirements.txt
├── .env.sample         # `.env` にコピーして編集
├── README.md
├── README.ja.md
├── LICENSE
└── outputs/            # 実行時に生成(gitignore)
```

## トラブルシューティング

**ブラウザに `Connection errored out. Failed to fetch` が出る**
ハードリロードするか、プライベートウィンドウで開き直してください。
古いセッションのフロントエンドキャッシュが原因です。

**話者判別のチェックボックスが押せない**
`HF_TOKEN` を設定したうえで、モデルライセンスに同意しているか確認してください。

**文字起こしが非常に遅い**
`tiny` または `base` モデルに切り替えてください。大きいモデルは
GPU が無い環境では CPU がボトルネックになります。

## ライセンス

[MIT License](LICENSE) の下で公開しています。

本プロジェクトは以下のオープンソースソフトウェアに依存しています:

- `faster-whisper` (MIT)
- `openai-whisper` モデル重み (MIT)
- `pyannote.audio` および `pyannote/speaker-diarization-3.1`
  (独自の研究用ライセンス — 商用利用前に要確認)
- `gradio` (Apache-2.0)

## コントリビューション

Issue や Pull Request を歓迎します。
大きな変更については、事前に Issue で相談してください。
