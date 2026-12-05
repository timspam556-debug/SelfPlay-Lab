"""Atomic full-state checkpoints for trusted local training runs."""

import os
from pathlib import Path


def save_training(path, model, champion, replay, rng, records, config):
    import torch

    path = Path(path)
    tmp = path.with_suffix(".tmp")
    data = {
        "version": 1,
        "config": dict(config),
        "model": model.net.state_dict(),
        "optimizer": model.optimizer.state_dict(),
        "champion": champion.net.state_dict() if champion else None,
        "replay": [
            (torch.as_tensor(x), torch.as_tensor(m), torch.as_tensor(p), int(z))
            for x, m, p, z in replay
        ],
        "rng": rng.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all()
        if model.device.type == "cuda"
        else None,
        "records": records,
        "xpu_rng": torch.xpu.get_rng_state_all()
        if model.device.type == "xpu"
        else None,
    }
    torch.save(data, tmp)
    os.replace(tmp, path)


def restore_training(path, model, champion, replay, rng, config):
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != 1:
        raise ValueError("Unsupported checkpoint version")
    previous = dict(data["config"])
    if "search_budgets" in config:
        previous.setdefault("search_budgets", None)
    allowed = {"iterations", "output", "resume"}
    if {k: v for k, v in previous.items() if k not in allowed} != {
        k: v for k, v in config.items() if k not in allowed
    }:
        raise ValueError("Resume configuration differs from saved run")
    model.net.load_state_dict(data["model"])
    model.optimizer.load_state_dict(data["optimizer"])
    if champion is not None:
        champion.net.load_state_dict(data["champion"])
    replay.clear()
    replay.extend((x.numpy(), m.numpy(), p.numpy(), z) for x, m, p, z in data["replay"])
    rng.setstate(data["rng"])
    torch.set_rng_state(data["torch_rng"])
    if data["cuda_rng"] is not None:
        torch.cuda.set_rng_state_all(data["cuda_rng"])
    if data.get("xpu_rng") is not None:
        torch.xpu.set_rng_state_all(data["xpu_rng"])
    return data["records"]
