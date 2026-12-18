#!/usr/bin/env python3
"""
Zero-dependency procedural WAV music synthesizer (48kHz 16-bit stereo PCM, directly compatible
with LIghtJUNction/video-shell `audio A bgm.wav`).

Usage:
  python3 scripts/synth_music.py --notes "C4,E4,G4,C5" --bpm 120 --out bgm.wav
"""
import argparse
import math
import struct
import wave

NOTE_SEMITONES = {
    "C": -9, "C#": -8, "Db": -8, "D": -7, "D#": -6, "Eb": -6,
    "E": -5, "F": -4, "F#": -3, "Gb": -3, "G": -2, "G#": -1,
    "Ab": -1, "A": 0, "A#": 1, "Bb": 1, "B": 2,
}


def note_to_freq(note: str) -> float:
    note = note.strip()
    if note in ("R", "REST", "-"):
        return 0.0
    name = note[:-1]
    octave = int(note[-1])
    semi = NOTE_SEMITONES[name] + (octave - 4) * 12
    return 440.0 * (2.0 ** (semi / 12.0))


def synthesize_wav(notes: list[str], bpm: float, out_path: str, sr: int = 48000, volume: float = 0.35):
    beat_sec = 60.0 / max(bpm, 20.0)
    frames = bytearray()
    for n in notes:
        freq = note_to_freq(n)
        n_samples = int(sr * beat_sec)
        for i in range(n_samples):
            t = i / sr
            # Smooth ADSR-like attack/release envelope to avoid clicks
            env = min(1.0, i / max(1, int(0.015 * sr))) * min(1.0, (n_samples - i) / max(1, int(0.04 * sr)))
            if freq > 0:
                val = (
                    0.65 * math.sin(2.0 * math.pi * freq * t)
                    + 0.25 * math.sin(4.0 * math.pi * freq * t)
                    + 0.10 * math.sin(6.0 * math.pi * freq * t)
                ) * env * volume
            else:
                val = 0.0
            s16 = max(-32767, min(32767, int(val * 32767)))
            frames.extend(struct.pack("<hh", s16, s16))  # 48kHz stereo 16-bit PCM

    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def main():
    parser = argparse.ArgumentParser(description="FoldMind procedural 48kHz WAV music synthesizer")
    parser.add_argument("--notes", type=str, default="C4,E4,G4,B4,C5,G4,E4,C4")
    parser.add_argument("--bpm", type=float, default=120.0)
    parser.add_argument("--out", type=str, default="bgm.wav")
    args = parser.parse_args()
    notes = [x.strip() for x in args.notes.split(",") if x.strip()]
    synthesize_wav(notes, args.bpm, args.out)
    print(f"Synthesized {len(notes)} notes ({args.bpm} BPM) -> {args.out}")


if __name__ == "__main__":
    main()
