import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch import optim, nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from model.model_foldmind import FoldMindConfig
from dataset.lm_dataset import PretrainDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, SkipBatchSampler, resolve_dtype
from trainer.foldmind_optim import build_optimizer

warnings.filterwarnings('ignore')


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)
        labels = labels.to(args.device)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio, schedule=args.lr_schedule)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr * param_group.get('lr_scale', 1.0)

        with autocast_ctx:
            res = model(input_ids, labels=labels)
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps

        scaler.scale(loss).backward()

        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps
            current_aux_loss = res.aux_loss.item() if res.aux_loss is not None else 0.0
            current_logits_loss = current_loss - current_aux_loss
            current_lr = optimizer.param_groups[-1]['lr']
            eta_min = spend_time / max(step - start_step, 1) * (iters - step) // 60
            raw_m = model.module if isinstance(model, DistributedDataParallel) else model
            raw_m = getattr(raw_m, '_orig_mod', raw_m)
            loop_stats = getattr(raw_m.model, 'last_loop_stats', None)
            depth_str = f", mean_depth: {loop_stats['mean_depth']:.2f}" if loop_stats else ""
            Logger(f'Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}), loss: {current_loss:.4f}, logits_loss: {current_logits_loss:.4f}, aux_loss: {current_aux_loss:.4f}{depth_str}, lr: {current_lr:.8f}, epoch_time: {eta_min:.1f}min')
            if wandb:
                log_dict = {"loss": current_loss, "logits_loss": current_logits_loss, "aux_loss": current_aux_loss, "learning_rate": current_lr, "epoch_time": eta_min}
                if loop_stats: log_dict["mean_depth"] = loop_stats["mean_depth"]
                wandb.log(log_dict)

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = '_moe' if lm_config.use_moe else ''
            ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
            raw_model = model.module if isinstance(model, DistributedDataParallel) else model
            raw_model = getattr(raw_model, '_orig_mod', raw_model)
            state_dict = raw_model.state_dict()
            torch.save({k: v.half().cpu() for k, v in state_dict.items()}, ckp)
            if args.save_zstd:
                zst_ckp = f'{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.zst'
                raw_model.save_zstd(zst_ckp, mode=args.zstd_mode)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, scaler=scaler, epoch=epoch, step=step, wandb=wandb, save_dir='../checkpoints')
            model.train()
            del state_dict

        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniMind Pretraining")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument('--save_weight', default='pretrain', type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=2, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=5e-4, help="初始学习率")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="线性warmup占总步数比例，0为关闭")
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu", help="训练设备")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=8, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=1000, help="模型保存间隔")
    parser.add_argument('--hidden_size', default=768, type=int, help="隐藏层维度")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="隐藏层数量")
    parser.add_argument('--max_seq_len', default=340, type=int, help="训练的最大截断长度（中文1token≈1.5~1.7字符）")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="是否使用MoE架构（0=否，1=是）")
    parser.add_argument('--seed', default=42, type=int, help="随机种子（DDP下每个rank为seed+rank，每轮为seed+epoch）")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="预训练数据路径")
    parser.add_argument('--from_weight', default='none', type=str, help="基于哪个权重训练，为none则从头开始")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="是否自动检测&续训（0=否，1=是）")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="MiniMind-Pretrain", help="wandb项目名")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="是否使用torch.compile加速（0=否，1=是）")
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adamw", "muon"], help="优化器选择")
    parser.add_argument("--lr_schedule", type=str, default="cosine", choices=["cosine", "wsd"], help="学习率调度策略")
    parser.add_argument("--use_looped_transformer", default=0, type=int, choices=[0, 1], help="是否启用自适应深度循环Transformer")
    parser.add_argument("--num_prelude_layers", default=1, type=int, help="循环前序层数")
    parser.add_argument("--num_loop_layers", default=2, type=int, help="循环核心共享层数")
    parser.add_argument("--num_coda_layers", default=1, type=int, help="循环后序层数")
    parser.add_argument("--max_loops", default=4, type=int, help="最大循环深度")
    parser.add_argument("--loop_prior_prob", default=0.5, type=float, help="PonderNet几何先验停机概率")
    parser.add_argument("--ponder_loss_coef", default=0.01, type=float, help="Ponder KL正则系数")
    parser.add_argument("--use_gated_attn", default=0, type=int, choices=[0, 1], help="是否启用Gated Attention")
    parser.add_argument("--use_value_residual", default=0, type=int, choices=[0, 1], help="是否启用Value Residual")
    parser.add_argument("--use_resid_lambdas", default=0, type=int, choices=[0, 1], help="是否启用可学习残差缩放")
    parser.add_argument("--logit_softcap", default=0.0, type=float, help="Logit Soft-Capping阈值（0为关闭）")
    parser.add_argument("--use_aux_free_moe", default=0, type=int, choices=[0, 1], help="是否启用无辅助损失MoE负载均衡")
    parser.add_argument("--n_shared_experts", default=0, type=int, help="MoE共享专家数量")
    parser.add_argument("--use_primitive_bank", default=0, type=int, choices=[0, 1], help="是否启用可微基础原语函数调用库(Neural-Symbolic ALU)")
    parser.add_argument("--primitive_dim", default=32, type=int, help="基础原语ALU并行通道维度")
    parser.add_argument("--primitive_call_cost", default=1e-3, type=float, help="原语调用稀疏正则系数")
    parser.add_argument("--use_lz_input", default=0, type=int, choices=[0, 1], help="是否启用LZ77压缩输入指针嵌入")
    parser.add_argument("--use_shared_basis", default=0, type=int, choices=[0, 1], help="是否启用跨层共享基矩阵去重(SharedBasisLinear)")
    parser.add_argument("--shared_basis_rank", default=32, type=int, help="共享基矩阵低秩特化秩大小")
    parser.add_argument("--save_zstd", default=0, type=int, choices=[0, 1], help="是否额外导出zstd深度压缩权重(.zst)")
    parser.add_argument("--zstd_mode", type=str, default="int8_zstd", choices=["bf16_naive", "bf16_shuffle", "int8_zstd"], help="zstd压缩模式")
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 配置目录、模型参数、检查ckp ==========
    os.makedirs(args.save_dir, exist_ok=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    lm_config = FoldMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
        use_looped_transformer=bool(args.use_looped_transformer),
        num_prelude_layers=args.num_prelude_layers,
        num_loop_layers=args.num_loop_layers,
        num_coda_layers=args.num_coda_layers,
        max_loops=args.max_loops,
        loop_prior_prob=args.loop_prior_prob,
        ponder_loss_coef=args.ponder_loss_coef,
        use_gated_attn=bool(args.use_gated_attn),
        use_value_residual=bool(args.use_value_residual),
        use_resid_lambdas=bool(args.use_resid_lambdas),
        logit_softcap=args.logit_softcap,
        use_aux_free_moe=bool(args.use_aux_free_moe),
        n_shared_experts=args.n_shared_experts,
        use_primitive_bank=bool(args.use_primitive_bank),
        primitive_dim=args.primitive_dim,
        primitive_call_cost=args.primitive_call_cost,
        use_lz_input=bool(args.use_lz_input),
        use_shared_basis=bool(args.use_shared_basis),
        shared_basis_rank=args.shared_basis_rank,
    )
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight, save_dir='../checkpoints') if args.from_resume==1 else None
    
    # ========== 3. 设置混合精度 ==========
    device_type = "cuda" if torch.device(args.device).type == "cuda" else "cpu"
    args.dtype = resolve_dtype(args.dtype, args.device)
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.cuda.amp.autocast(dtype=dtype)
    
    # ========== 4. 配wandb ==========
    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get('wandb_id') if ckp_data else None
        resume = 'must' if wandb_id else None
        wandb_run_name = f"MiniMind-Pretrain-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume)
    
    # ========== 5. 定义模型、数据、优化器 ==========
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)
    train_ds = PretrainDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.cuda.amp.GradScaler(enabled=(args.dtype == 'float16'))
    optimizer = build_optimizer(model, optimizer_name=args.optimizer, lr=args.learning_rate)
    
    # ========== 6. 从ckp恢复状态 ==========
    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data['model'])
        optimizer.load_state_dict(ckp_data['optimizer'])
        if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
        start_epoch = ckp_data['epoch']
        start_step = ckp_data.get('step', 0)
    
    # ========== 7. 编译和分布式包装 ==========
    if args.use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    
    # ========== 8. 开始训练 ==========
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
        loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=True)
        if skip > 0: 
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始')
            train_epoch(epoch, loader, len(loader) + skip, start_step, wandb)
        else:
            train_epoch(epoch, loader, len(loader), 0, wandb)
    
    # ========== 9. 清理分布进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()