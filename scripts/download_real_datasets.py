"""
Download real datasets from HuggingFace `jingyaogong/minimind_dataset`:
  1. agent_rl_math.jsonl (full, 17.5 MB)
  2. First N lines of pretrain_t2t_mini.jsonl (streamed, no 1.2 GB full download needed)
  3. First N lines of sft_t2t_mini.jsonl (streamed, no 1.6 GB full download needed)
"""
import argparse
import os
import urllib.request
from huggingface_hub import hf_hub_download, hf_hub_url


def stream_first_n_lines(repo_id: str, filename: str, out_path: str, max_lines: int):
    url = hf_hub_url(repo_id=repo_id, filename=filename, repo_type="dataset")
    print(f"Streaming {max_lines} lines from {filename} -> {out_path} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "FoldMind/1.0"})
    count = 0
    total_bytes = 0
    with urllib.request.urlopen(req, timeout=60) as resp, open(out_path, "wb") as out_f:
        for line in resp:
            if not line.strip():
                continue
            out_f.write(line)
            total_bytes += len(line)
            count += 1
            if count >= max_lines:
                break
    print(f"  Saved {count} lines ({total_bytes / 1024 / 1024:.2f} MB) -> {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pretrain_lines", type=int, default=25000)
    parser.add_argument("--sft_lines", type=int, default=25000)
    args = parser.parse_args()

    os.makedirs("dataset", exist_ok=True)
    math_p = hf_hub_download(
        repo_id="jingyaogong/minimind_dataset",
        filename="agent_rl_math.jsonl",
        repo_type="dataset",
        local_dir="dataset",
    )
    print(f"Downloaded full real math dataset -> {math_p} ({os.path.getsize(math_p)/1024/1024:.2f} MB)")

    stream_first_n_lines("jingyaogong/minimind_dataset", "pretrain_t2t_mini.jsonl", "dataset/real_pretrain_25k.jsonl", args.pretrain_lines)
    stream_first_n_lines("jingyaogong/minimind_dataset", "sft_t2t_mini.jsonl", "dataset/real_sft_25k.jsonl", args.sft_lines)


if __name__ == "__main__":
    main()
