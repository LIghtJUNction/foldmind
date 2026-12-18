"""
FoldMind Native Omni-Modal Encoders (Image, Audio, Video -> Unified 2-Simplicial Token Space).

Projects raw sensory tensors directly into FoldMind's hidden_size embedding space with
modality-type embeddings, enabling Global Causal 2-Simplicial Attention to jointly attend
over ordered cross-modal evidence pairs (e.g., video_patch x audio_frame).

Supported modalities:
  - Image: [B, 3, H, W]       -> Conv2d patch embed (16x16) -> [B, N_img, hidden_size]
  - Audio: [B, 1, T_samples]  -> Strided Conv1d frontend    -> [B, N_aud, hidden_size]
  - Video: [B, T, 3, H, W]    -> Conv3d tubelet embed       -> [B, N_vid, hidden_size]
"""
import base64
import io
import os
import struct
import subprocess
import wave
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MOD_TEXT = 0
MOD_IMAGE = 1
MOD_AUDIO = 2
MOD_VIDEO = 3


class OmniModalEncoder(nn.Module):
    """
    Lightweight native omni-modal frontend for FoldMind.
    All modalities map into the exact same hidden_size with learned modality embeddings.
    """

    def __init__(self, hidden_size: int, image_patch_size: int = 16, video_tube_t: int = 2):
        super().__init__()
        self.hidden_size = hidden_size
        self.image_patch_size = image_patch_size
        self.video_tube_t = video_tube_t

        # 1. Image: 2D patch projection [B, 3, H, W] -> [B, N_img, D]
        self.image_patch_embed = nn.Conv2d(3, hidden_size, kernel_size=image_patch_size, stride=image_patch_size)
        self.image_norm = nn.RMSNorm(hidden_size)

        # 2. Audio: strided 1D waveform conv [B, 1, T] -> [B, N_aud, D]
        mid = max(32, hidden_size // 2)
        self.audio_conv = nn.Sequential(
            nn.Conv1d(1, mid, kernel_size=16, stride=8, padding=4),
            nn.SiLU(),
            nn.Conv1d(mid, hidden_size, kernel_size=16, stride=8, padding=4),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(8),  # bounded compact audio tokens for O(n^3) 2-Simplicial efficiency
        )
        self.audio_norm = nn.RMSNorm(hidden_size)

        # 3. Video: 3D spatio-temporal tubelet projection [B, 3, T, H, W] -> [B, N_vid, D]
        self.video_tube_embed = nn.Conv3d(
            3, hidden_size,
            kernel_size=(video_tube_t, image_patch_size, image_patch_size),
            stride=(video_tube_t, image_patch_size, image_patch_size),
        )
        self.video_norm = nn.RMSNorm(hidden_size)

        # Learned modality type embeddings (text=0, image=1, audio=2, video=3)
        self.modality_embed = nn.Embedding(4, hidden_size)

    def encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        # pixel_values: [B, 3, H, W] in [0, 1] or [-1, 1]
        x = self.image_patch_embed(pixel_values)  # [B, D, H', W']
        x = x.flatten(2).transpose(1, 2)          # [B, N_img, D]
        x = self.image_norm(x)
        mod = self.modality_embed.weight[MOD_IMAGE].view(1, 1, -1).to(x.dtype)
        return x + mod

    def encode_audio(self, audio_values: torch.Tensor) -> torch.Tensor:
        # audio_values: [B, 1, T] or [B, T]
        if audio_values.ndim == 2:
            audio_values = audio_values.unsqueeze(1)
        x = self.audio_conv(audio_values)         # [B, D, 8]
        x = x.transpose(1, 2)                     # [B, 8, D]
        x = self.audio_norm(x)
        mod = self.modality_embed.weight[MOD_AUDIO].view(1, 1, -1).to(x.dtype)
        return x + mod

    def encode_video(self, video_values: torch.Tensor) -> torch.Tensor:
        # video_values: [B, T, 3, H, W] -> permute to [B, 3, T, H, W]
        if video_values.ndim != 5:
            raise ValueError(f"Expected video_values [B, T, 3, H, W], got {tuple(video_values.shape)}")
        v = video_values.permute(0, 2, 1, 3, 4)
        if v.shape[2] < self.video_tube_t:
            v = F.pad(v, (0, 0, 0, 0, 0, self.video_tube_t - v.shape[2]))
        x = self.video_tube_embed(v)              # [B, D, T', H', W']
        x = x.flatten(2).transpose(1, 2)          # [B, N_vid, D]
        x = self.video_norm(x)
        mod = self.modality_embed.weight[MOD_VIDEO].view(1, 1, -1).to(x.dtype)
        return x + mod


# ============================================================================
# Lightweight Media Loaders (WAV / PNG-PPM / MP4 via ffmpeg)
# ============================================================================
def load_wav_tensor(path_or_bytes: bytes | str, max_samples: int = 16000) -> torch.Tensor:
    """Load mono float32 waveform [-1, 1] of shape [1, 1, T] from WAV file or raw bytes."""
    bio = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, (bytes, bytearray)) else open(path_or_bytes, "rb")
    try:
        with wave.open(bio, "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            n_frames = min(wf.getnframes(), max_samples * 4)
            raw = wf.readframes(n_frames)
    finally:
        bio.close()

    if sw == 2:
        count = len(raw) // 2
        samples = struct.unpack(f"<{count}h", raw)
        t = torch.tensor(samples, dtype=torch.float32) / 32768.0
        if n_ch > 1:
            t = t.view(-1, n_ch).mean(dim=-1)
    else:
        t = torch.zeros(max_samples, dtype=torch.float32)

    if t.numel() > max_samples:
        step = max(1, t.numel() // max_samples)
        t = t[::step][:max_samples]
    elif t.numel() < 64:
        t = F.pad(t, (0, 64 - t.numel()))
    return t.view(1, 1, -1)


def load_video_frames_tensor(video_path: str, num_frames: int = 4, size: int = 64) -> Optional[torch.Tensor]:
    """Decode `num_frames` RGB frames [1, T, 3, size, size] in [0, 1] using ffmpeg if available."""
    if not os.path.exists(video_path):
        return None
    cmd = [
        "ffmpeg", "-v", "error", "-i", video_path,
        "-vf", f"scale={size}:{size}", "-vframes", str(num_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    try:
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10, check=True)
        frame_bytes = size * size * 3
        n_got = len(proc.stdout) // frame_bytes
        if n_got == 0:
            return None
        arr = torch.frombuffer(bytearray(proc.stdout[: n_got * frame_bytes]), dtype=torch.uint8)
        frames = arr.view(n_got, size, size, 3).permute(0, 3, 1, 2).float() / 255.0
        return frames.unsqueeze(0)  # [1, T, 3, H, W]
    except Exception:
        return None
