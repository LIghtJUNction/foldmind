import os
import time
import asyncio
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_foldmind import FoldMindConfig, FoldMindForCausalLM
from model.duplex_runtime import DuplexRuntime, InputChunk
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        cfg = FoldMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            num_attention_heads=args.num_attention_heads,
            max_position_embeddings=args.max_position_embeddings,
            simplicial_block_q=args.simplicial_block_q,
            simplicial_block_k=args.simplicial_block_k,
            use_moe=bool(args.use_moe),
        )
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join(args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        if ckp.endswith('.zst') or (not os.path.exists(ckp) and os.path.exists(ckp[:-4] + '.zst')):
            model = FoldMindForCausalLM.load_zstd(cfg, ckp if ckp.endswith('.zst') else ckp[:-4] + '.zst', device=args.device)
        else:
            model = FoldMindForCausalLM(cfg)
            model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="FoldMind 2-Simplicial 模型推理与对话")
    parser.add_argument('--load_from', default='model', type=str, help="模型加载路径（model=原生torch权重，其他路径=transformers格式）")
    parser.add_argument('--save_dir', default='out', type=str, help="模型权重目录")
    parser.add_argument('--weight', default='pretrain', type=str, help="权重名称前缀")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA权重名称（None表示不使用）")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank")
    parser.add_argument('--hidden_size', default=512, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=6, type=int, help="隐藏层数量")
    parser.add_argument('--num_attention_heads', default=8, type=int, help="2-Simplicial注意力头数")
    parser.add_argument('--max_position_embeddings', default=512, type=int, help="最大位置编码长度")
    parser.add_argument('--simplicial_block_q', default=16, type=int, help="分块大小Q")
    parser.add_argument('--simplicial_block_k', default=16, type=int, help="分块大小K")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE FFN（0=否，1=是）")
    parser.add_argument('--max_new_tokens', default=128, type=int, help="最大生成长度")
    parser.add_argument('--stream_mode', default='text', type=str, choices=['text', 'compact'], help="流式输出模式：text(完整正文) 或 compact(版本化紧凑线格式)")
    parser.add_argument('--duplex', default=1, type=int, choices=[0, 1], help="启用原生双工事件驱动运行时（默认1=开启）")
    parser.add_argument('--temperature', default=0.85, type=float, help="生成温度，控制随机性（0-1，越大越随机）")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus采样阈值（0-1）")
    parser.add_argument('--open_thinking', default=0, type=int, help="是否开启自适应思考（0=否，1=是）")
    parser.add_argument('--historys', default=0, type=int, help="携带历史对话轮数（需为偶数，0表示不携带历史）")
    parser.add_argument('--show_speed', default=1, type=int, help="显示decode速度（tokens/s）")
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu', type=str, help="运行设备")
    args = parser.parse_args()
    
    prompts = [
        '你有什么特长？',
        '为什么天空是蓝色的',
        '请用Python写一个计算斐波那契数列的函数',
        '解释一下"光合作用"的基本过程',
        '如果明天下雨，我应该如何出门',
        '比较一下猫和狗作为宠物的优缺点',
        '解释什么是机器学习',
        '推荐一些中国的美食'
    ]
    
    conversation = []
    model, tokenizer = init_model(args)

    if args.duplex == 1:
        async def _run_duplex_cli():
            rt = DuplexRuntime(model, tokenizer, torch.device(args.device), max_segment_tokens=args.max_new_tokens)
            await rt.start()
            print("[FoldMind Native Full-Duplex Runtime] 输入片段即时流式处理；输入 '等等' 可打断；输入 '/end' 结束回合，'/quit' 退出。")

            async def _printer():
                while True:
                    frame = await rt.output_queue.get()
                    if frame.is_correction:
                        print("\n🔄 [更正] ", end="", flush=True)
                    if frame.text:
                        print(frame.text, end="", flush=True)
                    if frame.is_final:
                        print(f"\n  [v{frame.state_version} | gen={frame.gen_id} | proc_tok={rt.metrics.model_processed_tokens}]", flush=True)

            p_task = asyncio.create_task(_printer())
            seq = 0
            loop = asyncio.get_running_loop()
            try:
                while True:
                    line = await loop.run_in_executor(None, lambda: input("\n🎙️> "))
                    if line.strip() == "/quit":
                        break
                    seq += 1
                    if line.strip() == "/end":
                        await rt.push_input(InputChunk(seq, "text", f"u_{seq}", "", kind="end_turn"))
                    else:
                        await rt.push_input(InputChunk(seq, "text", f"u_{seq}", line))
            finally:
                p_task.cancel()
                await rt.close()

        asyncio.run(_run_duplex_cli())
        return

    input_mode = int(input('[0] 自动测试\n[1] 手动输入\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        if 'pretrain' in args.weight:
            inputs = tokenizer.bos_token + prompt
        else:
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='', flush=True)
        st = time.time()
        stats = {}
        chunks = []
        for chunk in model.generate_stream(
            inputs=inputs["input_ids"],
            tokenizer=tokenizer,
            attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p,
            temperature=args.temperature,
            stream_mode=args.stream_mode,
            stats=stats,
        ):
            if isinstance(chunk, bytes):
                txt = chunk.decode("utf-8", errors="replace")
            else:
                txt = chunk
            print(txt, end="", flush=True)
            chunks.append(txt)
        response = "".join(chunks)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = stats.get("model_generated_tokens", 0)
        print(
            f'\n[Speed]: {gen_tokens / max(time.time() - st, 1e-6):.2f} model_tok/s | '
            f'expanded={stats.get("expanded_bytes", 0)}B | wire={stats.get("wire_bytes", 0)}B | '
            f'cache_len={stats.get("cache_seq_len", 0)}\n\n'
        ) if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()