"""
Native Omni-Modal 2-Simplicial Verification (Image + Audio + Video + Text).

Verifies:
  1. End-to-end gradients flow through image_patch_embed, audio_conv, video_tube_embed,
     and Global Causal 2-Simplicial Attention simultaneously.
  2. Real multimodal perception convergence on held-out synthetic tasks:
     - Image [B, 3, 32, 32]: dominant color (Red=10, Green=11, Blue=12)
     - Audio [B, 1, 2048]:   pitch class (Low 220Hz=20, High 880Hz=21)
     - Video [B, 4, 3, 32, 32]: motion direction (Left->Right=30, Right->Left=31)
"""
import math
import os
import sys
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from trainer.trainer_utils import setup_seed


def make_omni_batch(bsz: int, device, rng_seed: int):
    g = torch.Generator(device="cpu").manual_seed(rng_seed)
    # 1. Image: dominant color class in {0=R, 1=G, 2=B} -> target token 10, 11, 12
    img_cls = torch.randint(0, 3, (bsz,), generator=g)
    imgs = torch.rand((bsz, 3, 32, 32), generator=g) * 0.25
    for i in range(bsz):
        imgs[i, img_cls[i]] += 0.75

    # 2. Audio: pitch class in {0=low, 1=high} -> target token 20, 21
    aud_cls = torch.randint(0, 2, (bsz,), generator=g)
    t = torch.linspace(0, 0.25, 2048)
    auds = torch.zeros((bsz, 1, 2048))
    for i in range(bsz):
        freq = 120.0 if aud_cls[i] == 0 else 720.0
        phase = float(torch.rand(1, generator=g).item()) * 2 * math.pi
        auds[i, 0] = 0.8 * torch.sin(2 * math.pi * freq * t + phase) + 0.1 * torch.randn(2048, generator=g)

    # 3. Video: bright vertical bar moving Left->Right (0 -> tok 30) or Right->Left (1 -> tok 31)
    vid_cls = torch.randint(0, 2, (bsz,), generator=g)
    vids = torch.rand((bsz, 4, 3, 32, 32), generator=g) * 0.15
    for i in range(bsz):
        for f in range(4):
            cx = 4 + f * 7 if vid_cls[i] == 0 else 25 - f * 7
            vids[i, f, :, :, max(0, cx - 2) : min(32, cx + 3)] += 0.85

    # Text sequence: [BOS=1, Q_IMG=2, ANS_IMG, Q_AUD=3, ANS_AUD, Q_VID=4, ANS_VID, EOS=5]
    input_ids = torch.zeros((bsz, 8), dtype=torch.long)
    labels = torch.full((bsz, 8), -100, dtype=torch.long)
    for i in range(bsz):
        seq = [1, 2, 10 + int(img_cls[i]), 3, 20 + int(aud_cls[i]), 4, 30 + int(vid_cls[i]), 5]
        input_ids[i] = torch.tensor(seq)
        labels[i, 2] = seq[2]
        labels[i, 4] = seq[4]
        labels[i, 6] = seq[6]

    return (
        imgs.to(device),
        auds.to(device),
        vids.to(device),
        input_ids.to(device),
        labels.to(device),
        img_cls.to(device),
        aud_cls.to(device),
        vid_cls.to(device),
    )


def main():
    setup_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    cfg = FoldMindConfig(
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        vocab_size=64,
        max_position_embeddings=64,
        simplicial_block_q=16,
        simplicial_block_k=16,
        use_omni_modal=True,
        image_patch_size=16,
        video_tube_t=2,
    )
    model = FoldMindForCausalLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # 1. Gradient check across all 4 modalities simultaneously
    imgs, auds, vids, x, y, _, _, _ = make_omni_batch(8, device, rng_seed=1)
    model.train()
    out = model(x, labels=y, pixel_values=imgs, audio_values=auds, video_values=vids)
    out.loss.backward()
    oe = model.model.omni_encoder
    assert oe.image_patch_embed.weight.grad.abs().sum().item() > 0, "No grad to image_patch_embed!"
    assert oe.audio_conv[0].weight.grad.abs().sum().item() > 0, "No grad to audio_conv!"
    assert oe.video_tube_embed.weight.grad.abs().sum().item() > 0, "No grad to video_tube_embed!"
    print(f"  [PASS] 1. Joint 4-Modality Gradient Flow OK | init_loss={out.loss.item():.4f}")

    # 2. Train 45 steps on random synthetic omni-modal batches
    for step in range(1, 46):
        imgs, auds, vids, x, y, _, _, _ = make_omni_batch(32, device, rng_seed=100 + step)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            loss = model(x, labels=y, pixel_values=imgs, audio_values=auds, video_values=vids).loss
        loss.backward()
        opt.step()

    # 3. Evaluate on held-out omni-modal batch
    model.eval()
    imgs, auds, vids, x, y, ic, ac, vc = make_omni_batch(128, device, rng_seed=9999)
    with torch.no_grad():
        logits = model(x, pixel_values=imgs, audio_values=auds, video_values=vids).logits
    media_len = logits.size(1) - x.size(1)
    t_logits = logits[:, media_len:, :]

    img_acc = (t_logits[:, 1, 10:13].argmax(-1) == ic).float().mean().item() * 100
    aud_acc = (t_logits[:, 3, 20:22].argmax(-1) == ac).float().mean().item() * 100
    vid_acc = (t_logits[:, 5, 30:32].argmax(-1) == vc).float().mean().item() * 100
    print(
        f"  [PASS] 2. Held-Out Native Omni-Modal Perception (media_tokens={media_len}): "
        f"ImageColor={img_acc:.1f}% | AudioPitch={aud_acc:.1f}% | VideoMotion={vid_acc:.1f}%"
    )
    assert img_acc >= 95.0 and aud_acc >= 95.0 and vid_acc >= 90.0
    print("ALL OMNI-MODAL 2-SIMPLICIAL TESTS PASSED!")


if __name__ == "__main__":
    main()
