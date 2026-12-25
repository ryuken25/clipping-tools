# Clipping Tools

Paste a long video. The AI model you choose reads the transcript, looks at the best parts, and picks the moments worth clipping. You approve them, and the tool renders finished 9:16 clips.

![From a link to finished clips](showcase/process.gif)

[Watch the process as a video](showcase/process.mp4)

## Made with this

Everything on [Moment Nyelip](https://www.youtube.com/channel/UCC4EFcDZVKVWNonwpthFwvw) was made with this tool.

| | | |
|---|---|---|
| [![Aku cinta janda](showcase/clips/aku-cinta-janda.gif)](showcase/clips/aku-cinta-janda.mp4) | [![Kiki punya pacar bunting?](showcase/clips/kiki-pacar-bunting.gif)](showcase/clips/kiki-pacar-bunting.mp4) | [![Syahrini pengen kuliahin berondong](showcase/clips/syahrini-berondong.gif)](showcase/clips/syahrini-berondong.mp4) |
| [On YouTube](https://www.youtube.com/shorts/IxH1g_PSEV8) | [On YouTube](https://www.youtube.com/shorts/55wezo-8iTU) | [On YouTube](https://www.youtube.com/shorts/7WnEsbgLE-k) |

I started building it on October 1, 2026, a few days before the first video went up on that channel. It has made the channel's clips since then, and most of the rules in it come from clips that did not work the first time.

## Use any AI model

Open the AI settings, enter a base URL, an API key and a model name. Anything that speaks the OpenAI chat format works: OpenAI, Gemini, Anthropic, DeepSeek, OpenRouter, Ollama, LM Studio, or your own server.

![AI settings](showcase/settings.png)

"Simpan dan tes" sends one small request and then checks what the model can see:

| The model accepts | How it judges a moment |
|---|---|
| Video | Watches the clip, picture and sound |
| Images only | Looks at up to 24 frames next to the transcript |
| Text only | Reads the transcript |

You can set a separate model for watching video and a backup model for when the first one fails. The key is saved in `settings.json` on your computer, which git ignores. It is only sent to the base URL you entered it for.

## How it works

1. Paste a YouTube link or pick a video file.
2. The transcript comes from YouTube subtitles, or from Whisper on your own computer when there are none.
3. The model scans the whole transcript in windows and scores what it finds. It then watches the strongest candidates and corrects where they start and end.
4. You see every moment on a timeline with its score, the reason, and several opening titles. Change the title or the cut if you want.
5. Rendering adds speaker-following crops, word-by-word captions, zooms, and sound effects where the style of the video allows them. It then checks the finished file and re-renders what fails.

![Choosing moments](showcase/moments.png)

![A finished clip](showcase/results.png)

The recording above is sped up. It uses a 66-minute episode and DeepSeek V4.1 Flash. The model proposed 12 moments in about 6 minutes for $0.0013, with the download and transcript already on disk. The first render of a clip took about 8 minutes on an RTX 4070 laptop, and each automatic fix adds a similar amount.

The episode is [KEJAR SETORAN - PRAZ TEGUH KAGET DENGAN PERJUANGAN MONGOL UNTUK ANAKNYA](https://www.youtube.com/watch?v=NS2R2SnfbHM) by Tuah Kreasi, used under its Creative Commons Attribution licence. It was cut, cropped and captioned here. [Watch one of the finished clips](showcase/clips/demo-mongol-takut-jarum.mp4).

## Install

You need Python 3.11 or newer and [ffmpeg](https://ffmpeg.org/download.html). It was built and tested on Windows 11.

```
git clone https://github.com/ryuken25/clipping-tools
cd clipping-tools
```

On Windows, double-click `start.bat`. The first start installs the Python packages. Anywhere else:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python app.py
```

The app opens at `http://127.0.0.1:8765` and only accepts connections from your own computer.

Optional extras, installed in the same environment:

- `python setup_models.py` lets the crop recognise faces across shots (37 MB).
- The CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) lets Whisper use an NVIDIA card. Without it Whisper runs on the CPU, which is slow for long videos.
- `pip install speechbrain` tells speakers apart by voice.

Whisper downloads its own model (about 3 GB) the first time it is needed.

## Good to know

- The interface, the titles and the prompts are in Indonesian. Set another spoken language under AI settings for the transcript.
- Links work for YouTube. For other sites, download the video first and pick the file.
- Clip videos you made, have permission for, or that carry a licence that allows it.
- Tests: `python tests/test_router.py`

## Credits

Built by [ryuken25](https://github.com/ryuken25). It uses ffmpeg, yt-dlp, faster-whisper, OpenCV, ONNX Runtime and Flask. Fonts, sounds and models are listed in [clipper/assets/CREDITS.md](clipper/assets/CREDITS.md).
