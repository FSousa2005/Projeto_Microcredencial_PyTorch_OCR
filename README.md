# Reconhecimento de Escrita Manual com PyTorch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/FSousa2005/Projeto_Microcredencial_PyTorch_OCR/blob/master/notebooks/Experimento_Comparativo_OCR_Colab.ipynb)

Este projeto enquadra-se no estudo de redes neuronais profundas aplicadas à Visão Computacional, com o objetivo de transcrever palavras manuscritas a partir de imagens.

## Autores
- **Alexandre Santos Sousa** — n.º 119030
- **Francisco Santos Sousa** — n.º 119121

---

## Objetivo do Projeto
Desenvolver, treinar e avaliar modelos em **PyTorch** capazes de processar imagens de palavras escritas à mão e convertê-las em texto digital, lidando com variabilidades na escrita como inclinação, espessura do traço e diferentes estilos caligráficos.

---

## Evolução do Projeto (V1 → V2)

### Versão 1 — Projeto inicial (Microcredencial de PyTorch)
A primeira versão ([`ProjetoNotebook.ipynb`](ProjetoNotebook.ipynb) e [`modelo78.pt`](modelo78.pt)) foi desenvolvida no âmbito de uma microcredencial de PyTorch, numa fase inicial de contacto com redes neuronais aplicadas a sequências. Essa implementação utilizava uma arquitetura CRNN de grande dimensão (**18 934 364 parâmetros**, **72,24 MB**) composta por dois blocos convolucionais e duas camadas BiGRU (`hidden=512`), mas apresentava limitações metodológicas e arquiteturais:
- a permutação `[N, C, H, W] → [N, H, C, W]` projetava a **altura** (`H=16`) como sequência temporal em vez da largura horizontal (`W`), reduzindo os *time steps* disponíveis e elevando a entrada das camadas recorrentes para `4096`;
- o treino decorria em blocos de 25 000 imagens sem conjunto de validação dedicado nem *early stopping*;
- a avaliação de caracteres recorria a comparação posicional direta em vez de distância de edição (Levenshtein / `CER`).

A V1 é mantida intacta no repositório como referência histórica (*baseline*).

### Versão 2 — Revisão e Estudo Comparativo Controlado
Posteriormente, com conhecimentos consolidados em arquiteturas sequenciais e avaliação experimental, o projeto foi revisto com o intuito de corrigir o pipeline, reduzir substancialmente o custo dos modelos e responder à seguinte pergunta de investigação:

> **Em que medida a utilização de camadas recorrentes melhora o reconhecimento de palavras manuscritas, comparativamente com uma arquitetura CNN mais simples, e essa melhoria justifica o custo computacional adicional?**

Na V2 implementaram-se três arquiteturas compactas partilhando exatamente o mesmo extrator convolucional (`CompactCNNBackbone`, com sequência horizontal `T=64`), avaliadas sob condições idênticas (mesma *seed* `42`, mesmo pré-processamento, otimizador `AdamW`, precisão mista `AMP`, `ReduceLROnPlateau` e *early stopping*):

1. **Modelo 1 — `CNN + CTC`** (`244 220` parâmetros, `0,94 MB`): extrator CNN → classificador linear → CTC Loss.
2. **Modelo 2 — `CNN + BiGRU + CTC`** (`445 948` parâmetros, `1,71 MB`): mesma CNN → 1 camada BiGRU (`hidden=128`) → classificador linear → CTC Loss.
3. **Modelo 3 — `CNN + BiLSTM + CTC`** (`511 996` parâmetros, `1,97 MB`): mesma CNN → 1 camada BiLSTM (`hidden=128`) → classificador linear → CTC Loss.

---

## Base de Dados
O projeto utiliza o dataset **Handwriting Recognition**, disponível no Kaggle.
- **Fonte:** [Kaggle - Handwriting Recognition Data](https://www.kaggle.com/datasets/landlord/handwriting-recognition/data)
- **Conteúdo:** Milhares de imagens de nomes próprios e apelidos, acompanhadas por ficheiros CSV contendo as etiquetas (*labels*) correspondentes (`399 398` amostras válidas após filtragem).
- **Partição experimental (V2):** Divisão determinística fixa **60/20/20** (treino / validação / teste) sem fuga de dados, testada em três escalas: **50k** (`30k/10k/10k`), **150k** (`90k/30k/30k`) e **250k** (`150k/50k/50k`).

---

## Configuração e Tecnologias
O projeto utiliza as seguintes bibliotecas e ferramentas:
- **Deep Learning:** `torch`, `torchvision` (`v2` para transformações).
- **Processamento de Dados:** `numpy`, `pandas` (e `polars` na V1 original).
- **Visualização:** `matplotlib` (e `seaborn` na V1 original).
- **Gestão de Imagem:** `PIL` (Pillow).
- **Métricas:** distância de Levenshtein (`CER`), `WER` e *Exact Word Accuracy* na V2 (`sklearn` para matriz de confusão na V1).

O código está configurado para detetar e utilizar aceleração por hardware automaticamente (**CUDA** para NVIDIA, **MPS** para Apple Silicon ou **CPU** como *fallback*).

---

## Fluxo de Trabalho

### 1. Pré-processamento
- **Redimensionamento:** Todas as imagens são convertidas para `64 × 256` píxeis para manter a consistência na entrada da rede.
- **Normalização:** Conversão para escala de cinza (`L`), tensores `float32` e escala `[0, 1]`.
- **Codificação (Charset):** Mapeamento de caracteres `ABCDEFGHIJKLMNOPQRSTUVWXYZ-` para índices numéricos (`1–27`). O índice `0` é reservado para o caractere *blank*, necessário para a função de perda **CTC Loss**.

### 2. Dataset Personalizado (`HandwritingDataset` / `CustomDataSet`)
Implementaram-se classes derivadas de `torch.utils.data.Dataset` para:
- filtrar automaticamente etiquetas inválidas (`UNREADABLE`, `EMPTY`, vazias ou fora do alfabeto definido) e ficheiros em falta;
- carregar imagens via `Pillow` (*lazy-loading* na V2 para reduzir o consumo de RAM);
- aplicar as transformações do `torchvision` de forma consistente entre todos os modelos.

### 3. Visualização e Avaliação
Os notebooks permitem validar o carregamento das amostras e comparar os modelos através de tabelas de métricas, curvas de convergência, análise de escala e exemplos qualitativos de acertos e erros.

---

## Resumo dos Resultados (Escala 250k — 150k/50k/50k, NVIDIA L4)

| Modelo | CER (%) | Exact Word Acc (%) | Parâmetros | Tamanho (MB) | Latência média (ms) | Throughput (img/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v1_modelo78` (ref) | 8,29 | 73,80 | 18 934 364 | 72,24 | 1,78 | 6 316,1 |
| `cnn_ctc`* | 5,16 | 78,47 | 244 220 | 0,94 | 0,82 | 8 509,2 |
| **`cnn_bigru_ctc`** | **3,43** | **85,25** | **445 948** | **1,71** | **1,08** | **8 137,1** |
| `cnn_bilstm_ctc` | 3,34 | 85,72 | 511 996 | 1,97 | 1,28 | 7 738,7 |

*\*Na escala `250k`, a `cnn_ctc` sofreu early stopping prematuro (época `4/8`). Na escala `150k` (convergência completa dos três modelos), obteve `80,54%` de palavras exatas (`4,59%` CER) face a `84,44%` (BiGRU) e `84,09%` (BiLSTM).*

- A adição de uma camada recorrente bidirecional melhora de forma consistente a exatidão de palavra completa (**+3,55 a +6,56 p.p.** nas escalas com convergência completa).
- A arquitetura **`CNN + BiGRU + CTC`** apresenta a melhor relação entre qualidade e eficiência: desempenho próximo da BiLSTM (diferença < `0,55 p.p.`), com **12,9% menos parâmetros**, menor latência e maior *throughput*. Face à V1 original, reduz os parâmetros em **42,5×** e aumenta a exatidão de palavra completa em **+11,45 p.p.**

O relatório completo (todas as escalas `50k`/`150k`/`250k`, relação entre `WER` e exatidão de palavra isolada, análise qualitativa de erros, limitações e conclusão) encontra-se em [`docs/EXPERIMENTS_AND_RESULTS.md`](docs/EXPERIMENTS_AND_RESULTS.md), e os dados brutos em [`results/comparison_table.csv`](results/comparison_table.csv).

---

## Estrutura do Repositório

```text
Projeto_Microcredencial_PyTorch_OCR/
├── src/
│   ├── dataset.py          # Filtragem, pré-processamento 64×256 e divisão fixa 60/20/20
│   ├── models.py           # CompactCNNBackbone partilhado, 3 variantes V2 e RedeNeuronalV1
│   ├── metrics.py          # CER, WER, Exact Word Accuracy e benchmark de inferência/VRAM
│   └── train_eval.py       # Treino padronizado com AMP, early stopping e retoma
├── notebooks/
│   └── Experimento_Comparativo_OCR_Colab.ipynb  # Experiência V2 (Google Colab / local)
├── docs/
│   └── EXPERIMENTS_AND_RESULTS.md               # Relatório experimental completo
├── results/
│   └── comparison_table.csv                     # Tabela de resultados medidos (NVIDIA L4)
├── ProjetoNotebook.ipynb   # Notebook original da V1 (preservado como referência)
├── modelo78.pt             # Pesos originais da V1
└── Imagens/                # Diagramas da V1
```

---

## Como Executar

### Opção 1 — Google Colab (recomendado)
Aceder ao notebook através do botão **Open in Colab** no topo deste documento (com GPU ativa, ex.: L4 ou T4). O notebook clona o repositório, descarrega o dataset via `kagglehub` e executa a comparação nas escalas `50k`, `150k` e `250k`.

### Opção 2 — Execução local
1. **Instalar as dependências:**
   ```bash
   pip install torch torchvision pillow numpy pandas matplotlib
   ```
   *(Para executar a V1 original, instalar adicionalmente `polars seaborn scikit-learn tqdm`.)*
2. **Preparar os dados:** colocar a pasta `Dados Handwriting Recognition` em `Dados/` e abrir [`notebooks/Experimento_Comparativo_OCR_Colab.ipynb`](notebooks/Experimento_Comparativo_OCR_Colab.ipynb).
