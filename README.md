# ARBO ASR ID — Live WebAssembly Demo

100% client-side Indonesian Speech-to-Text (ASR) running directly in your browser via WebAssembly (0% server cost, audio never leaves your device).

- **Live Demo (GitHub Pages)**: https://arbo-team.github.io/arbo-asr-id-demo/
- **Main Repository (Training, Evaluation, ITN, Benchmarks)**: https://github.com/ARBO-TEAM/arbo-asr-id
- **Base Model**: [Cactus-Compute/whistle](https://huggingface.co/Cactus-Compute/whistle)

## Features

- 29.35 MB W4A8 quantized Indonesian ASR model (`whistle-id-v1-polish.cact`) cached once in the browser via Cache API.
- Direct browser microphone recording and audio file drag-and-drop (resampled to 16 kHz mono in-browser).
- Built-in Indonesian Inverse Text Normalization (`itn_id.js`) and 39 UMKM runtime keywords.
- Real-time latency telemetry: TTFT, decode speed (tok/s), total elapsed time, and RTF.
