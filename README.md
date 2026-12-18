# SyncDub AI: Multilingual Video Dubbing Engine (EN / HI / MR)

> Automated 6-stage Python pipeline (`SyncDub-AI-Multilingual-Video-Dubbing-Engine-EN-HI-MR-`) that dubs YouTube videos into **English**, **Hindi**, or **Marathi** while preserving original background music and instruments (`Demucs`), switching male/female voices per speaker (`edge-tts` + pitch detection), and syncing lip movements (`Wav2Lip`).

---

## Overview

**SyncDub AI** is a modular, Python 3.13-compatible video dubbing system that transforms any YouTube URL into a dubbed MP4. By separating spoken vocals from background music and sound effects early in the pipeline, it achieves cleaner transcription, more accurate lip-syncing, and a final soundtrack that keeps original background music and instrument quality intact.

---

## Architecture (6-Stage Pipeline)

```text
YouTube URL
   │
   ▼
[1. downloader.py]  ──► source_video.mp4 + source_audio.wav (16kHz mono PCM)
   │
   ▼
[2. separator.py]   ──► vocals_16k.wav (isolated speech)
                    └──► no_vocals.wav (background music, instruments & SFX)
   │
   ▼
[3. transcriber.py] ──► Timestamped segments: { start, end, text, gender }
   │
   ▼
[4. synthesizer.py] ──► dubbed_audio.wav (time-aligned, voice-only speech)
   │
   ▼
[5. lipsync.py]     ──► lipsynced_video.mp4 (source_video + dubbed_audio only)
   │
   ▼
[6. merger.py]      ──► output/dubbed_<lang>_<gender>.mp4 (lipsynced video + dubbed_audio + no_vocals)
