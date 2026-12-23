"""Reference recipe, one directed pair per rank per step, validation by scene."""

import hashlib
import json
import os
from collections import defaultdict
from datetime import timedelta
from statistics import fmean

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from src.assets import ROOT, SHA256, digest, verify
from src.datasets.hypersim import SOURCE, TARGET, Frame, load_data, stream
from src.losses.objective import PerceptualLosses
from src.models.da3 import load_student
from src.models.teacher import TeacherCache

from .checkpoints import atomic_torch, export_head
from .schedule import lr_at, order, steps_per_epoch
from .step import evaluate_pair, update


def frames(ids, pairs, records, device):
    for i, x, y in stream(ids, pairs, records):
        p = pairs[i]
        yield (
            i,
            Frame(records[p["source"]], x, SOURCE, device),
            Frame(records[p["target"]], y, TARGET, device),
        )


@torch.no_grad()
def validation(api, head, pl, val, records, rank, world, device):
    head.eval()
    local = []
    for i, a, b in frames(range(rank, len(val), world), val, records, device):
        torch.manual_seed(200000 + i)
        metrics = evaluate_pair(api, pl, a, b)
        local.append((val[i]["scene"], metrics))
    gathered = [local]
    if world > 1:
        gathered = [None] * world
        dist.all_gather_object(gathered, local)
    by_scene = defaultdict(list)
    for entries in gathered:
        for scene, metrics in entries:
            by_scene[scene].append(metrics)
    result = {
        k: fmean(fmean(row[k] for row in group) for group in by_scene.values())
        for k in local[0][1]
    }
    head.train()
    return result


def train(cfg, resume):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world != cfg["world_size"] or cfg["validation_pairs"] % world:
        raise ValueError(
            "Use torchrun with the configured worker count and evenly divisible validation split"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Training needs CUDA and gsplat. CPU is preview only.")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.set_num_threads(3)
    data = ROOT / cfg["data"]
    output = ROOT / cfg["output"]
    teacher_path = ROOT / cfg["sharp"]
    da3 = ROOT / cfg["da3"]
    records, pairs, val = load_data(data)
    if (len(pairs), len(val)) != (cfg["training_pairs"], cfg["validation_pairs"]):
        raise ValueError("Pair counts do not match config")
    if rank == 0:
        for file in ("config.json", "model.safetensors"):
            verify(da3 / file, file)
        verify(teacher_path, "sharp_2572gikvuh.pt")
    signature = hashlib.sha256()
    for file in ("paired_manifest.json", "pairs_train.csv", "pairs_validation.csv"):
        signature.update(digest(data / file).encode())
    signature.update(SHA256["sharp_2572gikvuh.pt"].encode())
    signature.update(json.dumps(cfg, sort_keys=True).encode())
    key = signature.hexdigest()
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=20))
    try:
        if rank == 0:
            output.mkdir(exist_ok=True, parents=True)
            if not resume and any(output.iterdir()):
                raise FileExistsError(
                    "Output directory is not empty. Choose another output or --resume."
                )
        if world > 1:
            dist.barrier()
        torch.manual_seed(cfg["seed"])
        api = load_student(da3, device, train=True)
        head = api.model.da3.gs_head
        params = list(head.parameters())
        opt = torch.optim.AdamW(params, lr=cfg["peak_lr"], weight_decay=cfg["weight_decay"])
        last = 0
        best = None
        if resume:
            ck = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
            if ck["signature"] != key:
                raise ValueError("Dataset or training settings changed")
            head.load_state_dict(ck["head"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            last, best = ck["epoch"], ck["best"]
            del ck
        if world > 1:
            api.model.da3.gs_head = DistributedDataParallel(
                head,
                device_ids=[device.index],
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )
        teacher = TeacherCache(records, pairs, device, teacher_path, output, key)
        pl = PerceptualLosses(device)
        n = steps_per_epoch(cfg)
        for epoch in range(last + 1, cfg["epochs"] + 1):
            summed = torch.zeros((), device=device)
            ids = order(cfg, epoch, rank)
            for step, (i, a, b) in enumerate(
                frames(ids, pairs, records, device), 1 + (epoch - 1) * n
            ):
                seed = cfg["seed"] + step * world + rank
                torch.manual_seed(seed)
                label, _ = teacher.get(i, a, b)
                # Teacher creation can consume random numbers on a cache miss.
                torch.manual_seed(seed)
                opt.param_groups[0]["lr"] = lr_at(cfg, step)
                loss = update(api, a, b, label, pl, opt, cfg["loss"], params)
                summed += loss
                if rank == 0 and (step == 1 or step % 50 == 0):
                    print(f"Epoch {epoch} step {step} rank0 loss {loss.item():.6f}", flush=True)
            teacher.model = None
            torch.cuda.empty_cache()
            if world > 1:
                dist.all_reduce(summed)
            scores = validation(api, head, pl, val, records, rank, world, device)
            if rank == 0:
                summary = dict(
                    epoch=epoch,
                    step=epoch * n,
                    loss=summed.item() / (n * world),
                    validation=scores,
                )
                print(json.dumps(summary), flush=True)
                (output / f"epoch_{epoch}.json").write_text(json.dumps(summary, indent=2))
                export_head(head, epoch * n, output / f"epoch_{epoch}.pt")
                criterion = (scores["lpips"], scores["target_mae"])
                if best is None or criterion <= best:
                    best = criterion
                    export_head(head, epoch * n, output / "best.pt")
                atomic_torch(
                    output / "resume.pt",
                    dict(
                        signature=key,
                        epoch=epoch,
                        best=best,
                        head=head.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                )
            if world > 1:
                dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
