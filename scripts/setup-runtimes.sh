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

if [ "$target" = "all" ] || [ "$target" = "fish-drama" ]; then
	provision_venv "fish-drama" \
		"mlx-audio==0.6.3" \
		"fastapi>=0.115.0" \
		"uvicorn>=0.32.0"
fi

echo "==> Done provisioning Kiwy isolated runtimes under $RUNTIMES_DIR"
