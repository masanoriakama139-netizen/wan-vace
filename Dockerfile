# Wan VACE＋服の範囲指定で、元動画の服の部分だけ描き直す機械のレシピ。
# Wan / H3 / Qwen / LTX の機械とは別物。そちらは触らない。
# 成人向け常時オン（切り替えなし）。
#
# 入れるもの:
# - 本体: PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge（GGUF）
#   high Q6_K 14,506,139,552バイト / low Q6_K 14,506,139,552バイト
#   Wan2.2-VACE-Fun-A14B にNSFW系を焼き込んだ版。作者推奨 CFG 1、4〜6ステップ×2段。
# - 指示を読む部品: umt5_xxl_fp8_e4m3fn_scaled（Comfy-Org/Wan-2.2、要バイト数確認）
# - VAE: wan_2.1_vae.safetensors 253,815,318バイト（Comfy-Org/Wan-2.2）
# - 範囲追跡: SAM2.1（kijai ComfyUI-segment-anything-2、モデルは実行時取得ではなく焼き込む）
# - GGUF読み込み: city96 ComfyUI-GGUF
#
# 受け取り注意: LoadVideo のプレビュー出力をできあがりと間違えない。
# アプリ側は SaveVideo の出力だけを保存し、元動画とハッシュ一致したら失敗として扱う。

FROM runpod/worker-comfyui:5.10.0-base

ARG COMFYUI_VERSION=v0.43.1
ARG SAM2_COMMIT=0c35fff5f382803e2310103357b5e985f5437f32
ARG GGUF_COMMIT=6ea2651e7df66d7585f6ffee804b20e92fb38b8a
RUN cd /comfyui && \
    git fetch --tags --depth 1 origin "refs/tags/${COMFYUI_VERSION}:refs/tags/${COMFYUI_VERSION}" && \
    git checkout "${COMFYUI_VERSION}" && \
    pip install --no-cache-dir -r requirements.txt && \
    git clone https://github.com/kijai/ComfyUI-segment-anything-2.git custom_nodes/ComfyUI-segment-anything-2 && \
    git -C custom_nodes/ComfyUI-segment-anything-2 checkout "${SAM2_COMMIT}" && \
    git clone https://github.com/city96/ComfyUI-GGUF.git custom_nodes/ComfyUI-GGUF && \
    git -C custom_nodes/ComfyUI-GGUF checkout "${GGUF_COMMIT}" && \
    for d in custom_nodes/ComfyUI-segment-anything-2 custom_nodes/ComfyUI-GGUF; do \
      if [ -f "$d/requirements.txt" ]; then pip install --no-cache-dir -r "$d/requirements.txt"; fi; \
    done && \
    pip install --no-cache-dir gguf opencv-python-headless && \
    python3 -c "import cv2, gguf; print('vace deps OK')"

# 登録確認: 実際にComfyUIをCPU起動し、必要ノード全部の登録と
# 読み込み失敗なしを確認する。無ければ組み立てを失敗させる（モデル取得前）。
RUN cd /comfyui && python3 - <<'PYEOF'
import json, subprocess, sys, time, urllib.request

need = [
    "WanVaceToVideo", "TrimVideoLatent", "UnetLoaderGGUF",
    "DownloadAndLoadSAM2Model", "Sam2VideoSegmentationAddPoints",
    "Sam2VideoSegmentation", "GrowMask", "LoadVideo", "SaveVideo",
    "CLIPLoader", "VAELoader", "CLIPTextEncode", "KSampler",
    "ModelSamplingSD3", "VAEDecode", "CreateVideo",
]
proc = subprocess.Popen(
    [sys.executable, "main.py", "--cpu", "--disable-auto-launch",
     "--listen", "127.0.0.1", "--port", "8189"],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
info = None
deadline = time.time() + 600
while time.time() < deadline:
    if proc.poll() is not None:
        break
    try:
        with urllib.request.urlopen(
                "http://127.0.0.1:8189/object_info", timeout=10) as r:
            info = json.load(r)
        break
    except Exception:
        time.sleep(5)
out = ""
try:
    proc.terminate()
    out, _ = proc.communicate(timeout=30)
except Exception:
    proc.kill()
    out, _ = proc.communicate()
if info is None:
    print(out[-8000:])
    sys.exit("ComfyUI did not start for node registration check")
missing = [n for n in need if n not in info]
if missing:
    print(out[-8000:])
    sys.exit(f"missing nodes: {missing}")
if "IMPORT FAILED" in out or "Failed to import" in out:
    print(out[-8000:])
    sys.exit("node pack import failed during registration check")
print("node registration OK:", ", ".join(need))
PYEOF

RUN cd /comfyui && \
    rm -rf .git custom_nodes/ComfyUI-segment-anything-2/.git custom_nodes/ComfyUI-GGUF/.git && \
    find /comfyui -type d -name __pycache__ -prune -exec rm -rf {} + && \
    rm -rf /root/.cache /var/lib/apt/lists/* /tmp/*

# 本体と部品を焼き込む。正確なバイト数で照合し、違えば失敗させる。
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae && \
    cd /comfyui/models/diffusion_models && \
    wget -q -O wan2.2_vace_nsfw_high_q6.gguf \
        https://huggingface.co/PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge/resolve/main/high_noise/Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_high.gguf && \
    test "$(stat -c%s wan2.2_vace_nsfw_high_q6.gguf)" -eq 14506139552 && \
    wget -q -O wan2.2_vace_nsfw_low_q6.gguf \
        https://huggingface.co/PineAmbassador/Wan2.2-VACE-Fun-A14B-NSFW_Merge/resolve/main/low_noise/Wan2.2-VACE-Fun-A14B-NSFW_Merge-Q6_K_low.gguf && \
    test "$(stat -c%s wan2.2_vace_nsfw_low_q6.gguf)" -eq 14506139552 && \
    cd /comfyui/models/vae && \
    wget -q -O wan_2.1_vae.safetensors \
        https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/vae/wan_2.1_vae.safetensors && \
    size=$(stat -c%s wan_2.1_vae.safetensors) && echo "vae bytes: $size" && \
    test "$size" -eq 253815318 && \
    cd /comfyui/models/text_encoders && \
    wget -q -O umt5_xxl_fp8_e4m3fn_scaled.safetensors \
        https://huggingface.co/Comfy-Org/Wan-2.2/resolve/main/split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors && \
    size=$(stat -c%s umt5_xxl_fp8_e4m3fn_scaled.safetensors) && echo "umt5 bytes: $size" && \
    test "$size" -eq 6735906897 && \
    ls -lh /comfyui/models/diffusion_models /comfyui/models/text_encoders /comfyui/models/vae
# TODO(組み立て前): umt5/vae の正確なバイト数とSAM2モデル配置を確定し、範囲照合を実サイズ固定に変える。
