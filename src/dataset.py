"""Carregamento, limpeza e divisão determinística 60/20/20 do dataset OCR."""

from __future__ import annotations

import csv
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2

# Constantes partilhadas (alinhadas com a V1 para comparabilidade direta)
IMG_HEIGHT = 64
IMG_WIDTH = 256
CHARSET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ-"
CHAR_TO_IDX: Dict[str, int] = {c: i + 1 for i, c in enumerate(CHARSET)}
CHAR_TO_IDX["blank"] = 0
IDX_TO_CHAR: Dict[int, str] = {v: k for k, v in CHAR_TO_IDX.items()}
NUM_CLASSES = len(CHAR_TO_IDX)  # 28 (blank + 27 caracteres)
_VALID_CHARS = set(CHARSET)


def get_default_transform() -> v2.Compose:
    """Pré-processamento idêntico para todos os modelos (64x256, escala de cinza, [0, 1])."""
    return v2.Compose([
        v2.Resize((IMG_HEIGHT, IMG_WIDTH)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])


def encode_labels(batch_labels: Sequence[str], char_to_idx: Dict[str, int] = CHAR_TO_IDX) -> Tuple[torch.Tensor, torch.Tensor]:
    """Codifica um lote de etiquetas para CTCLoss (targets 1D concatenados e comprimentos)."""
    targets: List[int] = []
    lengths: List[int] = []
    for lbl in batch_labels:
        seq = [char_to_idx[c] for c in lbl if c in char_to_idx and c != "blank"]
        targets.extend(seq)
        lengths.append(len(seq))
    return torch.tensor(targets, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)


@dataclass(frozen=True)
class SampleRecord:
    image_path: str
    label: str


def _resolve_split_files(data_root: Path) -> List[Tuple[Path, Path]]:
    """Deteta automaticamente os CSVs e pastas de imagens (suporta estrutura Kaggle/local)."""
    candidates = [
        ("written_name_train_v2.csv", ["train_v2/train", "train_v2"]),
        ("written_name_validation_v2.csv", ["validation_v2/validation", "validation_v2"]),
        ("written_name_test_v2.csv", ["test_v2/test", "test_v2"]),
    ]
    found: List[Tuple[Path, Path]] = []
    for csv_name, dir_opts in candidates:
        csv_path = data_root / csv_name
        if not csv_path.exists():
            continue
        for rel in dir_opts:
            img_dir = data_root / rel
            if img_dir.is_dir():
                found.append((csv_path, img_dir))
                break
    return found


def build_valid_pool(data_root: str | Path, seed: int = 42, verify_files: bool = True) -> List[SampleRecord]:
    """Agrega todas as amostras válidas disponíveis e baralha deterministicamente.

    Regras de filtragem (iguais para todos os modelos):
    - Remove etiquetas vazias, `UNREADABLE` ou `EMPTY`.
    - Normaliza para maiúsculas e mantém apenas palavras 100% contidas em `CHARSET`.
    - Opcionalmente verifica existência física do ficheiro de imagem.
    """
    root = Path(data_root)
    split_pairs = _resolve_split_files(root)
    if not split_pairs:
        raise FileNotFoundError(
            f"Nenhum CSV/diretório do dataset encontrado em: {root}. "
            "Esperados written_name_*_v2.csv e pastas train_v2/validation_v2/test_v2."
        )

    records: List[SampleRecord] = []
    for csv_path, img_dir in split_pairs:
        existing_files = (
            {entry.name for entry in os.scandir(img_dir) if entry.is_file() and entry.stat().st_size > 0}
            if verify_files
            else None
        )
        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                fname = (row.get("FILENAME") or "").strip()
                raw_lbl = (row.get("IDENTITY") or "").strip().upper()
                if not fname or not raw_lbl or raw_lbl in ("UNREADABLE", "EMPTY"):
                    continue
                if any(c not in _VALID_CHARS for c in raw_lbl):
                    continue
                if existing_files is not None and fname not in existing_files:
                    continue
                records.append(SampleRecord(image_path=str(img_dir / fname), label=raw_lbl))

    rng = random.Random(seed)
    rng.shuffle(records)
    return records


def make_fixed_60_20_20_splits(
    pool: Sequence[SampleRecord],
    total_samples: Optional[int] = None,
) -> Tuple[List[SampleRecord], List[SampleRecord], List[SampleRecord]]:
    """Cria divisões 60/20/20 fixas sem fuga de dados entre escalas.

    Primeiro particiona o pool global em 60% treino / 20% validação / 20% teste;
    se `total_samples` for indicado, seleciona prefixos proporcionais (60/20/20)
    de cada partição, garantindo que escalas menores são subconjuntos estritos
    de escalas maiores e sem contaminação entre splits.
    """
    n_pool = len(pool)
    n_train_all = int(n_pool * 0.60)
    n_val_all = int(n_pool * 0.20)

    train_all = list(pool[:n_train_all])
    val_all = list(pool[n_train_all : n_train_all + n_val_all])
    test_all = list(pool[n_train_all + n_val_all :])

    if total_samples is None or total_samples >= n_pool:
        return train_all, val_all, test_all

    n_train = min(int(total_samples * 0.60), len(train_all))
    n_val = min(int(total_samples * 0.20), len(val_all))
    n_test = min(total_samples - n_train - n_val, len(test_all))
    return train_all[:n_train], val_all[:n_val], test_all[:n_test]


class HandwritingDataset(Dataset):
    """Dataset PyTorch lazy-loading (eficiente em RAM) para imagens de palavras manuscritas."""

    def __init__(self, records: Sequence[SampleRecord], transform=None):
        self.records = list(records)
        self.transform = transform or get_default_transform()

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str]:
        rec = self.records[idx]
        try:
            with Image.open(rec.image_path) as img:
                img_gray = img.convert("L")
                tensor = self.transform(img_gray)
            return tensor, rec.label
        except (OSError, ValueError):
            # Fallback resiliente para imagens corrompidas raras (evita interromper treinos longos)
            fallback = Image.new("L", (IMG_WIDTH, IMG_HEIGHT), color=255)
            return self.transform(fallback), rec.label
