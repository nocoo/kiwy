#!/usr/bin/env bash
set -euo pipefail

KIWY_HOME="${KIWY_HOME:-$HOME/.kiwy}"
RUNTIMES_DIR="$KIWY_HOME/runtimes"
mkdir -p "$RUNTIMES_DIR"

provision_venv() {
	local rt_id="$1"
	shift
	local venv_dir="$RUNTIMES_DIR/$rt_id/.venv"
	echo "==> Provisioning isolated runtime: $rt_id ($venv_dir)"
	mkdir -p "$RUNTIMES_DIR/$rt_id"
	if [ ! -x "$venv_dir/bin/python" ]; then
		uv venv --python 3.12 "$venv_dir"
	fi
	uv pip install --python "$venv_dir/bin/python" "$@"
}

target="${1:-all}"

if [ "$target" = "all" ] || [ "$target" = "mlx-whisper" ]; then
	provision_venv "mlx-whisper" \
		"mlx-whisper>=0.4.3" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-qwen3" ]; then
	provision_venv "mlx-audio-qwen3" \
		"mlx-audio>=0.2.0" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-cohere" ]; then
	provision_venv "mlx-audio-cohere" \
		"mlx-audio @ git+https://github.com/Blaizzy/mlx-audio.git" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-aligner" ]; then
	provision_venv "mlx-audio-aligner" \
		"mlx-audio>=0.2.0" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-jev" ]; then
	provision_venv "mlx-audio-jev" \
		"mlx>=0.30" \
		"mlx-qwen-audio-jev @ git+https://github.com/vanch007/mlx-qwen-audio-jev.git@68db967fc0b1d2dd644d39e7ae3d0fcf273dc166" \
		"soundfile>=0.13" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-diarizer" ]; then
	provision_venv "mlx-audio-diarizer" \
		"mlx-audio>=0.6.0" \
		"numpy>=2.0" \
		"soundfile>=0.13" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"websockets>=14.0" \
		"python-multipart>=0.0.12"
fi

if [ "$target" = "all" ] || [ "$target" = "fish-drama" ]; then
	provision_venv "fish-drama" \
		"mlx-audio==0.6.3" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-audio-tts" ]; then
	provision_venv "mlx-audio-tts" \
		"mlx-audio==0.6.3" \
		"numpy>=2.0" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-fish-thinker" ]; then
	provision_venv "mlx-fish-thinker" \
		"mlx>=0.32.0" \
		"mlx-lm>=0.32.0" \
		"transformers>=4.50.0" \
		"numpy>=2.0" \
		"soundfile>=0.13" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0"
fi

if [ "$target" = "all" ] || [ "$target" = "mlx-fish-atd" ]; then
	provision_venv "mlx-fish-atd" \
		"mlx>=0.32.0" \
		"mlx-lm>=0.32.0" \
		"numpy>=2.0" \
		"soundfile>=0.13" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0" \
		"websockets>=14.0" \
		"python-multipart>=0.0.12"
fi

echo "==> Done provisioning Kiwy isolated runtimes under $RUNTIMES_DIR"
