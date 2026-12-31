"""The training loop of pretrain_v2.fit for runs that nobody watches. The mathematics of a step is the same. New:

- the whole state is saved every SAVE steps (two copies, so that a broken save never costs the run) and a stopped run goes on from there, also in another session;
- the order of the photos depends only on the seed and the step, so a run that was stopped sees the same photos as one that was not;
- a photo that cannot be read is replaced and counted, more than BAD of them stop the run;
- numbers that are not finite, or a network that has learned nothing after a quarter of the time, stop the run with a clear reason.
Exit codes: 0 finished, 3 not finished yet (time was over, state saved), 4 this arm does not learn, 5 numbers exploded, 6 the photos are broken.
"""
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist

import pretrain_v2 as base
from detector_v2 import ready

SAVE, BAD = 1000, 50
UNFINISHED, NOT_LEARNING, EXPLODED, BROKEN = 3, 4, 5, 6


class Order:
    """Endless batches of photo numbers for one GPU, from any step on."""

    def __init__(self, length, batch, world, rank, seed, first=0):
        self.length, self.batch, self.world, self.rank, self.seed, self.first = length, batch, world, rank, seed, first
        self.each = length // (batch * world)
        if not self.each:
            raise ValueError("fewer photos than one step needs")

    def __iter__(self):
        step, epoch, order = self.first, None, None
        while True:
            if step // self.each != epoch:
                epoch = step // self.each
                order = np.random.default_rng([self.seed, epoch]).permutation(self.length)
            k = step % self.each * self.batch * self.world
            yield order[k:k + self.batch * self.world][self.rank::self.world].tolist()
            step += 1


class Careful(torch.utils.data.Dataset):
    """Reads another photo if one is broken. The training loop can see how often that happened."""

    def __init__(self, data):
        self.data, self.bad = data, torch.zeros(1).share_memory_()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        for k in range(20):
            try:
                return self.data[(index + 7919 * k) % len(self.data)]
            except Exception as error:
                self.bad += 1
                print(f"photo {(index + 7919 * k) % len(self.data)} could not be used: {error!r}"[:300], flush=True)
        raise RuntimeError("twenty photos in a row could not be used")


def begin(seed, number):
    base.start_worker(seed, number)
    np.random.seed((seed + number) % 2 ** 32)


def loader_for(data, args, rank, world, first):
    # the changes of the photos also differ after a restart: the step belongs to the seed
    return torch.utils.data.DataLoader(data, batch_sampler=Order(len(data), args.batch, world, rank, args.seed, first), num_workers=args.workers, collate_fn=base.together,
                                       pin_memory=torch.cuda.is_available(), worker_init_fn=lambda n: begin(args.seed + 1000 * rank + 7 * first, n), timeout=600 if args.workers else 0,
                                       multiprocessing_context="fork" if args.workers and os.name == "posix" else None)


def write(state, folder):
    """Never leaves a half written file: first a new file, then the old one is moved aside."""
    new, now, old = (folder / n for n in ("state.new", "state.pt", "state.old"))
    torch.save(state, new)
    if now.exists():
        os.replace(now, old)
    os.replace(new, now)


def read(folder):
    for name in ("state.pt", "state.old", "state.new"):
        if (folder / name).exists():
            try:
                return torch.load(folder / name, map_location="cpu", weights_only=False)
            except Exception as error:
                print(f"{name} is broken, trying an older one: {error!r}"[:300], flush=True)
    return None


def fit(plain, ema, data, args, rank, world, device, extra, check=None, warmup=1000):
    """Trains until args.steps. check(model): a quick score between 0 and 1, asked after each quarter of the training."""
    start = time.time()
    args.out.mkdir(parents=True, exist_ok=True)
    options = {k: str(v) for k, v in vars(args).items() if k not in ("out", "hours", "coco", "workers")}
    optimizer = torch.optim.AdamW(base.weight_groups(plain, 0.03), lr=args.lr)
    top = [g["lr"] for g in optimizer.param_groups]
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    step, sums, lap, aside = 0, np.zeros(2), time.time(), 0.0  # aside: time for checks and saving, not for training
    state = read(args.out)
    if state:
        if state["options"] != options:
            raise SystemExit(f"the saved state belongs to another run: {[k for k in options if options[k] != state['options'].get(k)]}")
        plain.load_state_dict(state["model"])
        ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        step = state["step"]
        if rank == 0:
            print(f"goes on from step {step}", flush=True)
    model = torch.nn.parallel.DistributedDataParallel(plain, [rank] if device.type == "cuda" else None) if world > 1 else plain
    model.train()
    data = Careful(data)
    progress = getattr(data.data, "progress", None)
    if progress is not None:
        progress.fill_(step / args.steps)

    def together(value):
        """The same decision on every GPU."""
        flag = torch.tensor(float(value), device=device)
        if world > 1:
            dist.all_reduce(flag, dist.ReduceOp.MAX)
        return float(flag)

    def save():
        if rank == 0:
            write({"model": plain.state_dict(), "ema": ema.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "step": step, "options": options}, args.out)

    batches, first = iter(loader_for(data, args, rank, world, step)) if step < args.steps else None, step
    quarter = {round(args.steps * q / 4) for q in (1, 2, 3)} if check else set()
    while step < args.steps:
        images, boxes, labels, photo, _ = next(batches)
        for group, lr in zip(optimizer.param_groups, top):
            group["lr"] = lr * min(1, (step + 1) / warmup) * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(ready(images, device))
        loss, parts = base.loss_v2(out, boxes.to(device), labels.to(device), photo.to(device), None)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(plain.parameters(), 10.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        base.smooth(ema, plain, step)
        sums += (parts["heat"], parts["box"])
        if progress is not None:
            progress.fill_(step / args.steps)
        if step % 100 == 0 or step == args.steps:
            weights = sum(float(p.detach().abs().sum()) for p in plain.parameters())
            if together(not np.isfinite(sums).all() or not math.isfinite(weights)):
                raise SystemExit(EXPLODED)
            if together(float(data.bad)) > BAD:
                raise SystemExit(BROKEN)
        if step % 200 == 0:
            if rank == 0:
                row = {"step": step, "of": args.steps, "minutes": round((time.time() - start) / 60, 1), "heat": round(sums[0] / 200, 4), "box": round(sums[1] / 200, 4), "s per step": round((time.time() - lap - aside) / 200, 3), "bad photos": int(data.bad)}
                print(json.dumps(row), flush=True)
                with open(args.out / "log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
            sums[:], lap, aside = 0, time.time(), 0.0
        pause = time.time()
        if step in quarter:
            value = check(ema) if rank == 0 else 0.0
            value = together(value)
            if rank == 0:
                print(json.dumps({"step": step, "quick AP50": round(value, 4)}), flush=True)
                with open(args.out / "log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": step, "quick AP50": round(value, 4)}) + "\n")
            if value < args.least:
                raise SystemExit(NOT_LEARNING)
        over = step % 10 == 0 and together((time.time() - start) / 3600 >= args.hours)
        if step % SAVE == 0 or over:
            save()
        aside += time.time() - pause
        if over and step < args.steps:
            if rank == 0:
                print(f"time is over at step {step} of {args.steps}, the state is saved", flush=True)
            return False
    if rank == 0:
        torch.save({"model": {k: v.half() if v.is_floating_point() else v for k, v in ema.state_dict().items()}, "step": step, "size": args.size, **extra}, args.out / "last.tmp")
        os.replace(args.out / "last.tmp", args.out / "last.pt")
    return True
