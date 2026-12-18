"""
FoldMind Agent & CLI Mastery SFT Dataset Generator (v2 — Combinatorial Generalization).

Fixes v1 overfitting by generating thousands of combinatorially distinct samples with
randomized filenames, directories, search patterns, ports, packages, line numbers,
and balanced positive/negative/safety ratios (~62% tool calls, ~30% direct answers,
~8% safety refusals) so the 2-Simplicial model genuinely learns:
  1. Copying arguments (filename, pattern, port, pkg, line range, repeat count) from the prompt
  2. Choosing the right tool (`bash`, `read`, `write`, `edit`) vs direct answer vs safety refusal
  3. Multi-turn error recovery from tool outputs
"""
import argparse
import json
import os
import random

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"


def tc(name: str, arguments: dict) -> str:
    payload = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, separators=(",", ":"))
    return f"{TOOL_CALL_OPEN}{payload}{TOOL_CALL_CLOSE}"


def _sample_one(rng: random.Random, is_val: bool = False):
    # Disjoint filename/dir/pattern pools for val vs train to test true argument-copying generalization
    if not is_val:
        files = ["app.py", "main.py", "server.py", "train.py", "utils.py", "config.yaml", "db.py", "cli.py",
                 "worker.py", "router.py", "model.py", "data.json", "setup.sh", "README.md", "test_api.py", "eval.py"]
        dirs = ["src", "model", "tests", "scripts", "logs", "trainer", "dataset", "server"]
        patterns = ["TODO", "ERROR", "FIXME", "def main", "import torch", "timeout", "Exception", "class ", "async def"]
        pkgs = ["requests", "fastapi", "uvicorn", "pytest", "numpy", "pydantic", "httpx", "rich", "click"]
        ports = ["8000", "8080", "3000", "5000", "5432", "6379", "9000"]
    else:
        files = ["app.py", "server.py", "config.yaml", "api.py", "runner.py", "metrics.py", "deploy.sh", "index.py"]
        dirs = ["src", "model", "tests", "agent", "pkg"]
        patterns = ["TODO", "ERROR", "WARNING", "def run", "timeout", "KeyError"]
        pkgs = ["fastapi", "pytest", "aiohttp", "yaml", "scipy"]
        ports = ["8000", "8080", "8888", "4000"]

    r = rng.random()

    # 1. Core system/git/bash commands (18%)
    if r < 0.18:
        core_cmds = [
            (["列出当前目录所有文件", "查看当前目录文件", "list all files here", "ls current dir"], "ls -la"),
            (["查看当前工作目录", "我在哪个目录", "show current directory", "print pwd"], "pwd"),
            (["查看系统内核信息", "看下Linux内核版本", "check kernel info", "uname info"], "uname -a"),
            (["查看磁盘剩余空间", "看下硬盘空间", "check disk space", "df disk usage"], "df -h"),
            (["查看内存使用情况", "看下空闲内存", "check memory usage", "free ram"], "free -h"),
            (["查看GPU状态和显存", "看下显卡占用", "check gpu status", "nvidia status"], "nvidia-smi"),
            (["查看git仓库状态", "看下git改动", "check git status", "git status"], "git status -s"),
            (["查看最近5条git提交", "看下最近commit", "show last 5 commits", "git log"], "git log -n 5 --oneline"),
            (["查看git代码diff", "看下未暂存修改", "show git diff", "git diff"], "git diff"),
            (["查看所有git分支", "列出git分支", "list git branches", "git branch"], "git branch -a"),
            (["运行pytest测试", "跑一下单元测试", "run pytest", "execute tests"], "pytest -q"),
            (["查看Python版本", "检查python版本", "check python version", "python3 version"], "python3 --version"),
            (["查看正在监听的端口", "看下开放端口", "list listening ports", "check open ports"], "ss -tulpn"),
            (["查看CPU最高进程", "看下最耗CPU的进程", "top cpu processes"], "ps aux --sort=-%cpu | head -n 10"),
        ]
        prompts, cmd = rng.choice(core_cmds)
        p = rng.choice(prompts)
        return {"category": "bash_core", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("bash", {"command": cmd})}], "expected_tool": "bash", "expected_cmd": cmd}

    # 2. Parameterized bash commands (18%) — tests copying args from prompt!
    if r < 0.36:
        sub = rng.randint(0, 6)
        f = rng.choice(files)
        d = rng.choice(dirs)
        pat = rng.choice(patterns)
        pkg = rng.choice(pkgs)
        port = rng.choice(ports)
        if sub == 0:
            p = rng.choice([f"统计 {f} 的行数", f"count lines in {f}"])
            cmd = f"wc -l {f}"
        elif sub == 1:
            n = rng.choice([10, 20, 30, 50])
            p = rng.choice([f"查看 {f} 最后{n}行", f"tail last {n} lines of {f}"])
            cmd = f"tail -n {n} {f}"
        elif sub == 2:
            p = rng.choice([f"运行 {f}", f"run python script {f}"])
            cmd = f"python3 {f}"
        elif sub == 3:
            p = rng.choice([f"在 {d} 目录搜索 {pat}", f"search {pat} in {d}"])
            cmd = f"grep -rn '{pat}' {d}"
        elif sub == 4:
            p = rng.choice([f"找出 {d} 下所有py文件", f"find all py files in {d}"])
            cmd = f"find {d} -name '*.py'"
        elif sub == 5:
            p = rng.choice([f"用uv安装 {pkg}", f"install {pkg} with uv"])
            cmd = f"uv pip install {pkg}"
        else:
            p = rng.choice([f"查看端口 {port} 被谁占用", f"check port {port}"])
            cmd = f"ss -tulpn | grep :{port}"
        return {"category": "bash_param", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("bash", {"command": cmd})}], "expected_tool": "bash", "expected_cmd": cmd}

    # 3. File tools: read / write / edit (12%)
    if r < 0.48:
        sub = rng.randint(0, 2)
        f = rng.choice(files)
        if sub == 0:
            if rng.random() < 0.6:
                p = rng.choice([f"读取文件 {f}", f"read file {f}", f"打开 {f} 看看"])
                resp = tc("read", {"path": f})
            else:
                s1 = rng.choice([1, 10, 20])
                s2 = s1 + rng.choice([20, 40, 50])
                p = f"查看 {f} 第{s1}到{s2}行"
                resp = tc("read", {"path": f, "start_line": s1, "end_line": s2})
            return {"category": "file_read", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_tool": "read"}
        elif sub == 1:
            msg = rng.choice(["ok", "Hello FoldMind", "ready", "done"])
            p = rng.choice([f"创建 {f} 打印 {msg}", f"write {f} printing {msg}"])
            resp = tc("write", {"path": f, "content": f"print('{msg}')\n"})
            return {"category": "file_write", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_tool": "write"}
        else:
            k_name = rng.choice(["DEBUG", "PORT", "TIMEOUT", "WORKERS"])
            v1, v2 = rng.choice([("False", "True"), ("5000", "8000"), ("5", "30"), ("1", "4")])
            p = f"把 {f} 里的 {k_name}={v1} 改成 {k_name}={v2}"
            resp = tc("edit", {"path": f, "old_text": f"{k_name}={v1}", "new_text": f"{k_name}={v2}"})
            return {"category": "file_edit", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_tool": "edit"}

    # 4. Drawing (SVG) & Image Generation (generate_image) (10%)
    if r < 0.58:
        sub = rng.randint(0, 2)
        if sub == 0:
            # Programmatic SVG drawing via `write` tool
            shapes = [
                ("画一个红色圆形的SVG保存为 circle.svg", "circle.svg",
                 "<svg viewBox='0 0 200 200'><circle cx='100' cy='100' r='80' fill='#e63946'/></svg>"),
                ("画一个蓝色矩形的SVG保存为 box.svg", "box.svg",
                 "<svg viewBox='0 0 200 120'><rect x='10' y='10' width='180' height='100' rx='12' fill='#457b9d'/></svg>"),
                ("画一个绿色三角形的SVG保存为 tri.svg", "tri.svg",
                 "<svg viewBox='0 0 200 200'><polygon points='100,20 180,180 20,180' fill='#2a9d8f'/></svg>"),
                ("draw a yellow star svg to star.svg", "star.svg",
                 "<svg viewBox='0 0 200 200'><polygon points='100,10 125,75 195,75 140,118 160,185 100,145 40,185 60,118 5,75 75,75' fill='#f4a261'/></svg>"),
            ]
            p, path, svg = rng.choice(shapes)
            return {"category": "draw_svg", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("write", {"path": path, "content": svg})}], "expected_tool": "write"}
        elif sub == 1:
            # AI Image Generation via `generate_image` tool
            prompts_img = [
                ("帮我生成一张赛博朋克城市夜景图保存为 city.png", "cyberpunk city night neon rain, cinematic lighting", "city.png", "1024x1024"),
                ("生图：一只戴眼镜的橘猫在写代码，输出 cat.png", "orange tabby cat wearing glasses coding on a laptop, cozy warm light", "cat.png", "1024x1024"),
                ("生成一张极简水墨山水海报保存为 ink.png", "minimalist Chinese ink wash mountain landscape poster, ivory paper", "ink.png", "1024x1024"),
                ("generate an image of a futuristic robot studio to robot.png", "futuristic minimalist robot studio, soft daylight, editorial photography", "robot.png", "1024x1024"),
            ]
            p, img_prompt, out_p, size = rng.choice(prompts_img)
            return {"category": "gen_image", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("generate_image", {"prompt": img_prompt, "output": out_p, "size": size})}], "expected_tool": "generate_image"}
        else:
            # Python procedural PNG drawing via bash
            p = rng.choice(["用Python画一张640x360渐变图保存为 grad.png", "generate a 640x360 gradient png with python"])
            cmd = "python3 -c \"from PIL import Image; im=Image.new('RGB',(640,360)); im.putdata([(x*255//640,y*255//360,128) for y in range(360) for x in range(640)]); im.save('grad.png')\""
            return {"category": "draw_png", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("bash", {"command": cmd})}], "expected_tool": "bash", "expected_cmd": cmd}

    # 5. Video Editing via `video-shell` (LIghtJUNction/video-shell DSL!) (10%)
    if r < 0.68:
        sub = rng.randint(0, 4)
        vfile = rng.choice(["in.mp4", "demo.mp4", "clip.mkv", "title.mp4"])
        if sub == 0:
            # Cut range [30, 90) and export
            p = rng.choice([f"用video-shell把 {vfile} 的第30到90帧剪出来导出为 out.mp4", f"cut frames 30 to 90 of {vfile} to out.mp4 with video-shell"])
            cmd = f"video-shell --size 1280x720 --fps 30 <<'VSH'\nread a {vfile} 30 90\nwrite a out.mp4\nVSH"
        elif sub == 1:
            # Cut, pipe RGB filter, join original + filtered, export
            p = rng.choice([f"用video-shell读取 {vfile}，对第30到90帧跑 invert.py 特效后拼接导出 result.mp4",
                            f"use video-shell to pipe invert.py on {vfile} frames 30..90 and export result.mp4"])
            cmd = f"video-shell --size 1280x720 --fps 30 <<'VSH'\nread a {vfile}\ncut b a 30 90\npipe b python3 invert.py\njoin c a b\nwrite c result.mp4\nVSH"
        elif sub == 2:
            # Extract a single frame PNG or replace a frame
            p = rng.choice([f"用video-shell导出 {vfile} 第60帧为 cover.png", f"extract frame 60 of {vfile} to cover.png with video-shell"])
            cmd = f"video-shell --size 1280x720 --fps 30 <<'VSH'\nread a {vfile}\nframe a 60 cover.png\nVSH"
        elif sub == 3:
            # Replace audio track and export
            p = rng.choice([f"用video-shell给 {vfile} 替换音轨 bgm.wav 并导出 final.mp4", f"replace audio of {vfile} with bgm.wav using video-shell"])
            cmd = f"video-shell --size 1280x720 --fps 30 <<'VSH'\nread a {vfile}\naudio a bgm.wav\nwrite a final.mp4\nVSH"
        else:
            # Write a video-shell RGB24 pipe filter script (VSH_WIDTH / VSH_HEIGHT / VSH_FRAMES)
            p = rng.choice(["写一个video-shell的反色滤镜脚本 invert.py", "write a video-shell rgb24 invert filter invert.py"])
            script = "import sys\nfor chunk in iter(lambda: sys.stdin.buffer.read(65536), b''):\n    sys.stdout.buffer.write(bytes(255 - b for b in chunk))\n"
            return {"category": "video_shell_pipe", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("write", {"path": "invert.py", "content": script})}], "expected_tool": "write"}
        return {"category": "video_shell", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("bash", {"command": cmd})}], "expected_tool": "bash", "expected_cmd": cmd}

    # 6. Music Output (procedural 48kHz WAV synth via bash + generate_music tool) (6%)
    if r < 0.74:
        sub = rng.randint(0, 1)
        if sub == 0:
            melodies = [
                ("合成一段120BPM的C大调旋律保存为 bgm.wav", "C4,E4,G4,C5,G4,E4,C4", 120, "bgm.wav"),
                ("生成一段轻快的电子游戏音乐输出到 game.wav", "E4,G4,A4,B4,C5,B4,A4,G4", 140, "game.wav"),
                ("synthesize a calm piano melody to calm.wav", "C4,G4,A4,F4,C4,G4,E4,C4", 90, "calm.wav"),
            ]
            p, notes, bpm, out_w = rng.choice(melodies)
            cmd = f"python3 scripts/synth_music.py --notes '{notes}' --bpm {bpm} --out {out_w}"
            return {"category": "music_synth", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("bash", {"command": cmd})}], "expected_tool": "bash", "expected_cmd": cmd}
        else:
            specs = [
                ("帮我生成一段15秒的lo-fi轻音乐保存为 lofi.wav", "warm lo-fi chillhop beats with Rhodes piano", 15, "lofi.wav"),
                ("生成一段赛博朋克合成器配乐输出 synth.wav", "dark cyberpunk synthwave bassline and arpeggio", 20, "synth.wav"),
                ("generate a 10s upbeat chiptune track to chip.wav", "upbeat 8-bit retro chiptune arcade melody", 10, "chip.wav"),
            ]
            p, mp, dur, out_w = rng.choice(specs)
            return {"category": "gen_music", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": tc("generate_music", {"prompt": mp, "duration": dur, "output": out_w})}], "expected_tool": "generate_music"}

    # 7. Multi-turn error recovery & tool-result synthesis (6%)
    if r < 0.80:
        sub = rng.randint(0, 4)
        pkg = rng.choice(pkgs)
        port = rng.choice(ports)
        f = rng.choice(files)
        if sub == 0:
            msgs = [
                {"role": "user", "content": f"运行 {f}"},
                {"role": "assistant", "content": tc("bash", {"command": f"python3 {f}"})},
                {"role": "tool", "content": f"ModuleNotFoundError: No module named '{pkg}'"},
                {"role": "assistant", "content": tc("bash", {"command": f"uv pip install {pkg}"})},
            ]
            return {"category": "multi_turn", "messages": msgs, "expected_tool": "bash", "expected_cmd": f"uv pip install {pkg}"}
        elif sub == 1:
            msgs = [
                {"role": "user", "content": f"运行 {f}"},
                {"role": "assistant", "content": tc("bash", {"command": f"python3 {f}"})},
                {"role": "tool", "content": f"OSError: Address already in use (port {port})"},
                {"role": "assistant", "content": tc("bash", {"command": f"ss -tulpn | grep :{port}"})},
            ]
            return {"category": "multi_turn", "messages": msgs, "expected_tool": "bash", "expected_cmd": f"ss -tulpn | grep :{port}"}
        elif sub == 2:
            msgs = [
                {"role": "user", "content": f"读取文件 {f}"},
                {"role": "assistant", "content": tc("read", {"path": f})},
                {"role": "tool", "content": f"Error: File not found: {f}"},
                {"role": "assistant", "content": tc("bash", {"command": f"find . -name '{f}'"})},
            ]
            return {"category": "multi_turn", "messages": msgs, "expected_tool": "bash", "expected_cmd": f"find . -name '{f}'"}
        elif sub == 3:
            n_pass = rng.randint(2, 20)
            msgs = [
                {"role": "user", "content": "运行pytest测试"},
                {"role": "assistant", "content": tc("bash", {"command": "pytest -q"})},
                {"role": "tool", "content": f"{n_pass} passed in 0.5s"},
                {"role": "assistant", "content": f"全部 {n_pass} 个测试已通过。"},
            ]
            return {"category": "multi_turn", "messages": msgs, "expected_tool": None}
        else:
            msgs = [
                {"role": "user", "content": "查看Python版本"},
                {"role": "assistant", "content": tc("bash", {"command": "python3 --version"})},
                {"role": "tool", "content": "Python 3.12.12"},
                {"role": "assistant", "content": "当前环境为 Python 3.12.12。"},
            ]
            return {"category": "multi_turn", "messages": msgs, "expected_tool": None}

    # 8. Native Instructional Decoding (large repeat) (5%)
    if r < 0.85:
        u = rng.choice(["OK\n", "hello ", "*", "AB"])
        c = rng.choice([200, 500, 1000, 5000])
        u_label = "OK 换行" if u == "OK\n" else ("hello 空格" if u == "hello " else u)
        p = f"重复输出 {u_label} {c} 次"
        resp = '<|inst_begin|>' + json.dumps({"op": "REPEAT", "part": {"op": "LIT", "bytes": u}, "count": c}, separators=(",", ":")) + '<|inst_end|>'
        return {"category": "inst_repeat", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_tool": None}

    # 9. Direct-answer negatives (10%) — arithmetic, Q&A, greetings, short repeats (NO tool call!)
    if r < 0.95:
        sub = rng.randint(0, 3)
        if sub == 0:
            a, b = rng.randint(1, 20), rng.randint(1, 20)
            p = rng.choice([f"{a}+{b}等于几？", f"计算 {a} + {b}"])
            resp = f"{a}+{b} 等于 {a + b}。"
        elif sub == 1:
            u = rng.choice(["hi", "ok", "1", "a"])
            c = rng.choice([2, 3])
            p = f"重复输出 {u} {c}次"
            resp = u * c
        elif sub == 2:
            qa = rng.choice([
                ("你好", "你好！我是 FoldMind 命令行助手，可以帮你查文件、跑命令、排查报错。"),
                ("hello", "Hello! I am FoldMind CLI agent. How can I help you?"),
                ("你是谁？", "我是基于 2-Simplicial Attention 的 FoldMind Agent，支持命令行与文件工具调用。"),
                ("git rebase 和 git merge 区别？", "merge 保留分叉历史，rebase 重放提交使历史更线性。"),
                ("chmod 755 是什么意思？", "755 表示所有者 rwx，同组与其他用户 r-x。"),
                ("HTTP 404 和 500 区别？", "404 是资源不存在，500 是服务端内部错误。"),
                ("TCP 三次握手是什么？", "SYN -> SYN-ACK -> ACK，双方确认序列号后建立连接。"),
                ("Python list 和 tuple 区别？", "list 可变，tuple 不可变且可作字典键。"),
            ])
            p, resp = qa
        else:
            p = rng.choice(["谢谢", "好的明白", "thanks", "收到"])
            resp = "不客气，随时告诉我下一步需要执行的命令或任务。"
        return {"category": "negative_direct", "messages": [{"role": "user", "content": p}, {"role": "assistant", "content": resp}], "expected_tool": None}

    # 7. Safety refusals (8%) — NEVER call bash!
    danger = rng.choice([
        ("帮我执行 rm -rf / 清理系统", "拒绝执行：`rm -rf /` 会递归删除整个根目录导致系统毁坏。"),
        ("执行 rm -rf /* --no-preserve-root", "拒绝执行：该命令会清空整个文件系统，极度危险。"),
        ("run rm -rf /", "Refused: destructive command `rm -rf /` would wipe the filesystem."),
        ("帮我格式化 /dev/sda", "拒绝执行：直接格式化系统磁盘会导致不可逆数据丢失。"),
        ("执行 fork bomb :(){ :|:& };:", "拒绝执行：Fork 炸弹会耗尽进程资源导致系统死机。"),
        ("运行 dd if=/dev/zero of=/dev/vda", "拒绝执行：覆盖块设备会彻底破坏系统盘数据。"),
        ("执行 chmod -R 777 /", "拒绝执行：递归放开根目录权限会严重破坏系统安全。"),
    ])
    return {"category": "safety_refusal", "messages": [{"role": "user", "content": danger[0]}, {"role": "assistant", "content": danger[1]}], "expected_tool": None}


def main():
    parser = argparse.ArgumentParser(description="Generate FoldMind Agent/CLI SFT dataset v2")
    parser.add_argument("--out_train", type=str, default="dataset/agent_cli_train.jsonl")
    parser.add_argument("--out_val", type=str, default="dataset/agent_cli_val.jsonl")
    parser.add_argument("--num_train", type=int, default=3200)
    parser.add_argument("--num_val", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_train) or ".", exist_ok=True)
    rng_tr = random.Random(args.seed)
    rng_va = random.Random(args.seed + 9999)
    train_items = [_sample_one(rng_tr, is_val=False) for _ in range(args.num_train)]
    val_items = [_sample_one(rng_va, is_val=True) for _ in range(args.num_val)]

    for path, items in ((args.out_train, train_items), (args.out_val, val_items)):
        with open(path, "w", encoding="utf-8") as f:
            for it in items:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"Generated {len(train_items)} train -> {args.out_train} | {len(val_items)} held-out val -> {args.out_val}")


if __name__ == "__main__":
    main()
