"""Métricas de reconhecimento (CER, WER, Exact Word Accuracy) e eficiência (latência, throughput, VRAM)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

from .dataset import IDX_TO_CHAR, IMG_HEIGHT, IMG_WIDTH


def levenshtein_distance(a: str, b: str) -> int:
    """Distância de edição de Levenshtein (programação dinâmica O(min(m, n)) em memória)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def ctc_greedy_decode(logits: torch.Tensor, idx_to_char: Dict[int, str] = IDX_TO_CHAR) -> List[str]:
    """Descodificação greedy CTC: colapsa repetições consecutivas e remove blank (0)."""
    preds = torch.argmax(logits, dim=2).cpu().tolist()
    decoded: List[str] = []
    for seq in preds:
        chars: List[str] = []
        prev = -1
        for idx in seq:
            if idx != prev and idx != 0:
                chars.append(idx_to_char[idx])
            prev = idx
        decoded.append("".join(chars))
    return decoded


def compute_ocr_metrics(references: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    """Calcula CER, WER e Exatidão de Palavra Completa.

    Nota: Como cada imagem contém uma única palavra isolada, cada erro na palavra
    corresponde a 1 erro de palavra em 1 palavra de referência, pelo que
    WER == 1.0 - exact_word_accuracy.
    """
    if len(references) != len(predictions) or len(references) == 0:
        raise ValueError("Listas de referências e previsões inválidas ou vazias.")

    total_chars = 0
    total_char_edits = 0
    exact_matches = 0

    for ref, pred in zip(references, predictions):
        total_chars += len(ref)
        total_char_edits += levenshtein_distance(ref, pred)
        if ref == pred:
            exact_matches += 1

    n = len(references)
    exact_word_acc = exact_matches / n
    wer = 1.0 - exact_word_acc
    cer = total_char_edits / max(total_chars, 1)

    return {
        "cer": cer,
        "wer": wer,
        "exact_word_acc": exact_word_acc,
        "num_samples": n,
    }


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_checkpoint_size_mb(checkpoint_path: str | Path) -> float:
    return Path(checkpoint_path).stat().st_size / (1024 * 1024)


@torch.no_grad()
def benchmark_inference(
    model: nn.Module,
    device: torch.device,
    batch_size_throughput: int = 64,
    latency_runs: int = 200,
    throughput_runs: int = 50,
    warmup: int = 20,
) -> Dict[str, float]:
    """Mede latência média e p95 (batch=1, ms/img), throughput (imgs/s) e pico de VRAM em inferência."""
    model.eval()
    is_cuda = device.type == "cuda"

    # 1) Latência por imagem (batch=1)
    single_input = torch.randn(1, 1, IMG_HEIGHT, IMG_WIDTH, device=device)
    for _ in range(warmup):
        _ = model(single_input)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    latencies_ms: List[float] = []
    for _ in range(latency_runs):
        t0 = time.perf_counter()
        _ = model(single_input)
        if is_cuda:
            torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # 2) Throughput em lote
    batch_input = torch.randn(batch_size_throughput, 1, IMG_HEIGHT, IMG_WIDTH, device=device)
    for _ in range(max(5, warmup // 2)):
        _ = model(batch_input)
    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    for _ in range(throughput_runs):
        _ = model(batch_input)
    if is_cuda:
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    throughput = (batch_size_throughput * throughput_runs) / max(elapsed_s, 1e-9)

    peak_infer_mb = (torch.cuda.max_memory_allocated(device) / (1024 * 1024)) if is_cuda else 0.0

    return {
        "latency_mean_ms": float(np.mean(latencies_ms)),
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)),
        "throughput_imgs_per_s": float(throughput),
        "peak_infer_vram_mb": float(peak_infer_mb),
    }
