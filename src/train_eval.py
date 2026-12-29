"""Pipeline padronizado de treino, early stopping e avaliação para comparação justa."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from .dataset import (
    CHAR_TO_IDX,
    HandwritingDataset,
    SampleRecord,
    build_valid_pool,
    encode_labels,
    get_default_transform,
    make_fixed_60_20_20_splits,
)
from .metrics import (
    benchmark_inference,
    compute_ocr_metrics,
    count_trainable_parameters,
    ctc_greedy_decode,
    get_checkpoint_size_mb,
)
from .models import RedeNeuronalV1, build_model


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    seed: int = 42
    batch_size: int = 64
    max_epochs: int = 20
    patience: int = 4
    lr: float = 1e-3
    weight_decay: float = 1e-4
    num_workers: int = 2
    use_amp: bool = True
    grad_clip: float = 5.0


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: Optional[nn.CTCLoss] = None,
    collect_predictions: bool = False,
) -> Dict:
    model.eval()
    refs: List[str] = []
    preds: List[str] = []
    losses: List[float] = []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        if criterion is not None:
            log_probs = logits.log_softmax(dim=2)
            b, t, _ = log_probs.shape
            input_lengths = torch.full((b,), t, dtype=torch.long)
            targets, target_lengths = encode_labels(labels, CHAR_TO_IDX)
            loss = criterion(log_probs.permute(1, 0, 2), targets.to(device), input_lengths, target_lengths)
            if torch.isfinite(loss):
                losses.append(float(loss.item()))

        batch_preds = ctc_greedy_decode(logits)
        refs.extend(labels)
        preds.extend(batch_preds)

    metrics = compute_ocr_metrics(refs, preds)
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    if collect_predictions:
        metrics["references"] = refs
        metrics["predictions"] = preds
    return metrics


def train_and_evaluate_model(
    model_key: str,
    train_records: Sequence[SampleRecord],
    val_records: Sequence[SampleRecord],
    test_records: Sequence[SampleRecord],
    device: torch.device,
    checkpoint_dir: str | Path,
    cfg: TrainConfig = TrainConfig(),
    scale_tag: str = "full",
) -> Dict:
    """Treina um modelo com early stopping e devolve todas as 9 métricas + histórico + exemplos."""
    set_seed(cfg.seed)
    ckpt_dir = Path(checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{model_key}_{scale_tag}.pt"

    transform = get_default_transform()
    pin = device.type == "cuda"
    persist = cfg.num_workers > 0
    train_loader = DataLoader(
        HandwritingDataset(train_records, transform),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        HandwritingDataset(val_records, transform),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )
    test_loader = DataLoader(
        HandwritingDataset(test_records, transform),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=persist,
    )

    model = build_model(model_key).to(device)
    criterion = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    amp_enabled = cfg.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    best_val_cer = float("inf")
    best_epoch = 0
    epochs_without_improve = 0
    history: List[Dict[str, float]] = []

    train_start = time.perf_counter()
    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        ep_losses: List[float] = []
        ep_t0 = time.perf_counter()

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            targets, target_lengths = encode_labels(labels, CHAR_TO_IDX)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(imgs)
                log_probs = logits.log_softmax(dim=2)
                b, t, _ = log_probs.shape
                input_lengths = torch.full((b,), t, dtype=torch.long)
                loss = criterion(log_probs.permute(1, 0, 2), targets, input_lengths, target_lengths)

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            ep_losses.append(float(loss.item()))

        val_res = evaluate_loader(model, val_loader, device, criterion=criterion)
        scheduler.step(val_res["cer"])
        ep_time = time.perf_counter() - ep_t0

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(ep_losses)) if ep_losses else 0.0,
            "val_loss": val_res["loss"],
            "val_cer": val_res["cer"],
            "val_wer": val_res["wer"],
            "val_exact_word_acc": val_res["exact_word_acc"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_s": ep_time,
        }
        history.append(row)
        print(
            f"[{model_key} | {scale_tag}] Ep {epoch:02d}/{cfg.max_epochs} | "
            f"train_loss={row['train_loss']:.4f} | val_cer={row['val_cer']:.4f} | "
            f"val_acc={row['val_exact_word_acc']*100:.2f}% | {ep_time:.1f}s"
        )

        if val_res["cer"] < best_val_cer - 1e-4:
            best_val_cer = val_res["cer"]
            best_epoch = epoch
            epochs_without_improve = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= cfg.patience:
                print(f"  -> Early stopping na época {epoch} (melhor val_cer={best_val_cer:.4f} na ép. {best_epoch}).")
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_train_time_s = time.perf_counter() - train_start
    peak_train_vram_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 * 1024) if device.type == "cuda" else 0.0
    )

    # Carrega o melhor checkpoint para avaliação final em teste e benchmark de inferência
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_res = evaluate_loader(model, test_loader, device, criterion=criterion, collect_predictions=True)
    bench = benchmark_inference(model, device)

    refs = test_res.pop("references")
    preds = test_res.pop("predictions")
    correct_examples = []
    error_examples = []
    for rec, r, p in zip(test_records, refs, preds):
        item = {"image_path": rec.image_path, "true": r, "pred": p}
        if r == p and len(correct_examples) < 15:
            correct_examples.append(item)
        elif r != p and len(error_examples) < 25:
            error_examples.append(item)
        if len(correct_examples) >= 15 and len(error_examples) >= 25:
            break

    return {
        "model_key": model_key,
        "scale_tag": scale_tag,
        "split_sizes": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "trainable_params": count_trainable_parameters(model),
        "checkpoint_size_mb": get_checkpoint_size_mb(ckpt_path),
        "train_time_s": total_train_time_s,
        "peak_train_vram_mb": peak_train_vram_mb,
        "test_cer": test_res["cer"],
        "test_wer": test_res["wer"],
        "test_exact_word_acc": test_res["exact_word_acc"],
        "test_loss": test_res["loss"],
        **bench,
        "history": history,
        "correct_examples": correct_examples,
        "error_examples": error_examples,
        "predictions_sample": list(zip(refs[:200], preds[:200])),
    }


def evaluate_v1_reference(
    v1_checkpoint: str | Path,
    test_records: Sequence[SampleRecord],
    device: torch.device,
    batch_size: int = 64,
    num_workers: int = 2,
) -> Optional[Dict]:
    """Avalia o modelo V1 original (modelo78.pt) no mesmo conjunto de teste como referência."""
    ckpt = Path(v1_checkpoint)
    if not ckpt.exists():
        return None
    model = RedeNeuronalV1().to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    loader = DataLoader(
        HandwritingDataset(test_records, get_default_transform()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )
    res = evaluate_loader(model, loader, device, criterion=None, collect_predictions=False)
    bench = benchmark_inference(model, device)
    return {
        "model_key": "v1_reference_modelo78",
        "trainable_params": count_trainable_parameters(model),
        "checkpoint_size_mb": get_checkpoint_size_mb(ckpt),
        "test_cer": res["cer"],
        "test_wer": res["wer"],
        "test_exact_word_acc": res["exact_word_acc"],
        **bench,
    }


def run_scaling_experiment(
    data_root: str | Path,
    output_dir: str | Path,
    scales: Sequence[int] = (50_000, 150_000),
    model_keys: Sequence[str] = ("cnn_ctc", "cnn_bigru_ctc", "cnn_bilstm_ctc"),
    cfg: TrainConfig = TrainConfig(),
    v1_checkpoint: Optional[str | Path] = None,
    resume: bool = True,
) -> Dict:
    """Executa a experiência comparativa para várias escalas mantendo o split 60/20/20 fixo.

    Guarda `experiment_results.json` após cada modelo concluído e suporta retoma automática.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    results_file = out / "experiment_results.json"

    pool = build_valid_pool(data_root, seed=cfg.seed, verify_files=True)
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    print(f"Pool total válido: {len(pool):,} imagens | Dispositivo: {device} ({gpu_name})")

    if resume and results_file.exists():
        all_results = json.loads(results_file.read_text(encoding="utf-8"))
        all_results["device"] = gpu_name
        all_results["config"] = asdict(cfg)
        all_results["pool_size"] = len(pool)
        print(f"Resultados existentes carregados de {results_file} (retoma ativa).")
    else:
        all_results = {
            "device": gpu_name,
            "config": asdict(cfg),
            "pool_size": len(pool),
            "scales": {},
        }

    for total_n in scales:
        tag = f"{total_n // 1000}k" if total_n >= 1000 else str(total_n)
        train_rec, val_rec, test_rec = make_fixed_60_20_20_splits(pool, total_samples=total_n)
        print(f"\n================ ESCALA {tag} (60/20/20: {len(train_rec)}/{len(val_rec)}/{len(test_rec)}) ================")

        scale_out = all_results["scales"].setdefault(
            tag,
            {
                "split_sizes": {"train": len(train_rec), "val": len(val_rec), "test": len(test_rec)},
                "models": {},
            },
        )

        for mk in model_keys:
            if resume and mk in scale_out["models"]:
                print(f"[SKIP] {mk} na escala {tag} já concluído anteriormente.")
                continue
            res = train_and_evaluate_model(
                model_key=mk,
                train_records=train_rec,
                val_records=val_rec,
                test_records=test_rec,
                device=device,
                checkpoint_dir=out / "checkpoints",
                cfg=cfg,
                scale_tag=tag,
            )
            scale_out["models"][mk] = res
            results_file.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

        if v1_checkpoint is not None and not (resume and "v1_reference" in scale_out):
            v1_res = evaluate_v1_reference(v1_checkpoint, test_rec, device, batch_size=cfg.batch_size, num_workers=cfg.num_workers)
            if v1_res is not None:
                scale_out["v1_reference"] = v1_res
                results_file.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")

    return all_results
