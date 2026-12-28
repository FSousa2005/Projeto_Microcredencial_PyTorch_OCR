# Reconhecimento de Escrita Manual com PyTorch (OCR)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FSousa2005/Projeto_Microcredencial_PyTorch_OCR/blob/master/notebooks/Experimento_Comparativo_OCR_Colab.ipynb)

Este projeto estuda redes neuronais profundas em **PyTorch** para o reconhecimento de palavras manuscritas isoladas (*Handwriting Recognition*), comparando de forma controlada arquiteturas convolucionais e recorrentes treinadas com **CTC Loss**.

## Autores
- **Alexandre Santos Sousa** — n.º 119030
- **Francisco Santos Sousa** — n.º 119121

---

## Experiência Principal (V2 — Comparação Controlada)

**Pergunta de investigação:**
> *"Em que medida a utilização de camadas recorrentes melhora o reconhecimento de palavras manuscritas, comparativamente com uma arquitetura CNN mais simples, e essa melhoria justifica o custo computacional adicional?"*

### Modelos comparados (mesma CNN base, mesma *seed* e divisão fixa 60/20/20)
1. **`CNN + CTC`** (`244 220` parâmetros, `0,94 MB`): CNN compacta com sequência horizontal (`T=64`) → classificador linear → CTC Loss.
2. **`CNN + BiGRU + CTC`** (`445 948` parâmetros, `1,71 MB`): mesma CNN → camada BiGRU compacta (`hidden=128`) → classificador linear → CTC Loss.
3. **`CNN + BiLSTM + CTC`** (`511 996` parâmetros, `1,97 MB`): mesma CNN → camada BiLSTM compacta (`hidden=128`) → classificador linear → CTC Loss.
4. **Referência V1 (`modelo78.pt`)**: arquitetura original preservada em `ProjetoNotebook.ipynb` e avaliada no mesmo conjunto de teste como *baseline* histórica.

Os resultados completos, metodologia e análise estão documentados em [`docs/EXPERIMENTS_AND_RESULTS.md`](docs/EXPERIMENTS_AND_RESULTS.md).

---

## Estrutura do Repositório

```text
Projeto_Microcredencial_PyTorch_OCR/
├── src/
│   ├── dataset.py          # Filtragem, pré-processamento 64x256 e divisão fixa 60/20/20 por escala
│   ├── models.py           # CompactCNNBackbone partilhado, OCRModel (CNN/BiGRU/BiLSTM) e RedeNeuronalV1
│   ├── metrics.py          # CER, WER, Exact Word Accuracy, latência média/p95, throughput e VRAM
│   └── train_eval.py       # Ciclo de treino padronizado com AMP, early stopping e exportação JSON
├── notebooks/
│   └── Experimento_Comparativo_OCR_Colab.ipynb  # Notebook pronto para Google Colab e execução local
├── docs/
│   └── EXPERIMENTS_AND_RESULTS.md               # Relatório experimental completo
├── ProjetoNotebook.ipynb   # Notebook original V1 (mantido como referência)
├── modelo78.pt             # Pesos originais da V1
└── Imagens/                # Diagramas originais
```

---

## Como Executar

### Opção 1 — Google Colab (recomendado)
Clica no botão **Open in Colab** no topo deste README (ou abre `notebooks/Experimento_Comparativo_OCR_Colab.ipynb` no Colab com GPU T4 ativa). O notebook clona o repositório, descarrega o dataset automaticamente para o disco local rápido do Colab e executa todas as escalas (50k, 150k, 250k com split 60/20/20).

### Opção 2 — Execução local (GPU NVIDIA / CPU)
```bash
pip install torch torchvision pillow numpy pandas matplotlib
```
Coloca o dataset *Kaggle Handwriting Recognition* em `Dados/Dados Handwriting Recognition/` e abre `notebooks/Experimento_Comparativo_OCR_Colab.ipynb`.
