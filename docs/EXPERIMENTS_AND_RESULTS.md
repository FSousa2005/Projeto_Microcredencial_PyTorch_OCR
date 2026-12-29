# Experiência Comparativa e Resultados — Reconhecimento de Palavras Manuscritas (OCR)

## 1. Pergunta de Investigação

> **Em que medida a utilização de camadas recorrentes melhora o reconhecimento de palavras manuscritas, comparativamente com uma arquitetura CNN mais simples, e essa melhoria justifica o custo computacional adicional?**

---

## 2. Hipóteses Iniciais

Antes da recolha dos resultados experimentais, formularam-se três hipóteses testáveis:

- **H1 (Efeito da recorrência):** A introdução de uma camada recorrente bidirecional (BiGRU ou BiLSTM) sobre a sequência horizontal extraída pela CNN reduz o CER e aumenta a exatidão de palavra completa face ao modelo `CNN + CTC`, porque permite modelar contexto à esquerda e à direita em caracteres ambíguos ou ligados na caligrafia manuscrita.
- **H2 (BiGRU vs. BiLSTM):** A `CNN + BiGRU + CTC` atinge um desempenho próximo da `CNN + BiLSTM + CTC` com menor número de parâmetros, menor tamanho de *checkpoint* e menor latência, por não manter o estado de célula adicional da LSTM.
- **H3 (Escalabilidade com o volume de dados):** À medida que a dimensão do conjunto de dados aumenta (mantendo a divisão fixa 60/20/20 em 50k, 150k e 250k amostras), todos os modelos tendem a reduzir o erro, embora a diferença relativa entre a CNN pura e os modelos recorrentes possa variar consoante a capacidade do extrator convolucional e a estabilidade de convergência.

A seleção final do modelo recomendado baseou-se apenas nas medições obtidas na experiência.

---

## 3. Descrição dos Três Modelos (e Referência V1)

Para isolar o efeito da camada recorrente, os três modelos partilham **exatamente o mesmo extrator convolucional (`CompactCNNBackbone`)**, o mesmo *dropout* (`0,1`), o mesmo classificador linear de saída (28 classes: `ABCDEFGHIJKLMNOPQRSTUVWXYZ-` + `blank=0`) e a mesma função de perda (`CTCLoss`).

| Modelo | Extrator CNN partilhado | Camada de sequência | Parâmetros treináveis | Tamanho em disco |
| :--- | :--- | :--- | ---: | ---: |
| **Modelo 1 — `CNN + CTC`** | 4 blocos `Conv2d-BN-ReLU` + *pooling* assimétrico (`64×256 → T=64, C=128`) | Nenhuma | 244 220 | 0,94 MB |
| **Modelo 2 — `CNN + BiGRU + CTC`** | Idêntico ao Modelo 1 | 1 camada BiGRU (`hidden=128`, saída 256) | 445 948 | 1,71 MB |
| **Modelo 3 — `CNN + BiLSTM + CTC`** | Idêntico ao Modelo 1 | 1 camada BiLSTM (`hidden=128`, saída 256) | 511 996 | 1,97 MB |
| **Referência V1 (`modelo78.pt`)** | 2 blocos `Conv2d-BN-ReLU-MaxPool` (eixo vertical `T=16`, `input_size=4096`) | 2 camadas BiGRU (`hidden=512`) | 18 934 364 | 72,24 MB |

### Aproveitamento e preservação da V1

A implementação original da V1 (`ProjetoNotebook.ipynb` e `modelo78.pt`) foi mantida intacta como referência histórica e encapsulada em `RedeNeuronalV1` (`src/models.py`) apenas para avaliação no mesmo conjunto de teste. Na V1, a permutação `[N, C, H, W] → [N, H, C, W]` projetava a altura (`H=16`) como eixo temporal em vez da largura horizontal (`W`), gerando 18 934 364 parâmetros (72,24 MB). Nos três novos modelos, a sequência é extraída horizontalmente (`T=64`) com dimensões moderadas, adequadas a treino numa NVIDIA RTX 3050 (4 GB VRAM) ou numa GPU do Google Colab.

---

## 4. Metodologia Experimental

- **Ambiente de execução:** Google Colab, GPU **NVIDIA L4** (22,03 GB VRAM), PyTorch `2.14.1+cu130` (`notebooks/Experimento_Comparativo_OCR_Colab.ipynb`, commit `082ab88`).
- **Base de dados e filtragem:** *Kaggle Handwriting Recognition Dataset* (`pool_size = 399 398` imagens válidas após exclusão de etiquetas vazias, `UNREADABLE`, `EMPTY`, caracteres fora de `ABCDEFGHIJKLMNOPQRSTUVWXYZ-` e ficheiros ausentes ou vazios).
- **Divisão fixa 60/20/20 e escalas:** O conjunto válido é baralhado deterministicamente (`seed=42`) e particionado uma única vez em 60% treino, 20% validação e 20% teste. Em cada escala selecionam-se prefixos proporcionais de cada partição:
  - **50k:** 30 000 treino / 10 000 validação / 10 000 teste.
  - **150k:** 90 000 treino / 30 000 validação / 30 000 teste.
  - **250k:** 150 000 treino / 50 000 validação / 50 000 teste.
- **Pré-processamento:** Redimensionamento para `64 × 256` píxeis, escala de cinza (`L`) e normalização linear para `[0, 1]` (`float32`).
- **Condições de treino:** *Seed* fixa (`42`), otimizador `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` sobre `val_cer` (`factor=0,5`, `patience=2`), precisão mista (`AMP`), *gradient clipping* (`5,0`), `batch_size=128`, `num_workers=4`, máximo de 20 épocas e *early stopping* com paciência de 4 épocas.
- **Benchmark de inferência:** Latência média e `p95` com `batch=1` (200 execuções após *warm-up* com `torch.cuda.synchronize()`), *throughput* com `batch=64` (50 execuções) e pico de VRAM (`torch.cuda.max_memory_allocated()`), medidos sempre na mesma GPU L4.

---

## 5. Métricas

Avaliaram-se nove métricas por modelo e por escala (`src/metrics.py`):

1. **CER (*Character Error Rate*):** Distância de edição de Levenshtein acumulada dividida pelo total de caracteres de referência.
2. **WER (*Word Error Rate*):** Taxa de erro ao nível da palavra.
3. **Exatidão de palavra completa (*Exact Word Accuracy*):** Percentagem de imagens cuja previsão coincide integralmente com a etiqueta verdadeira.
4. **Parâmetros treináveis:** Contagem total de pesos atualizáveis.
5. **Tamanho guardado em disco (MB):** Dimensão do ficheiro `.pt` (`state_dict`).
6. **Tempo total de treino (s):** Tempo de relógio até convergência ou *early stopping*.
7. **Latência de inferência (ms):** Média e percentil 95 (`p95`) por imagem (`batch=1`).
8. **Throughput (imagens/s):** Cadência de inferência em lote (`batch=64`).
9. **Memória GPU máxima utilizada (MB):** Pico de VRAM alocada durante o treino.

### Relação entre WER e Exatidão de Palavra Completa neste dataset

Como cada imagem contém **uma única palavra isolada**, qualquer erro de um ou mais caracteres conta como 1 palavra incorreta em 1 palavra de referência. Por identidade direta:

$$\text{WER} = 1 - \text{Exact Word Accuracy}$$

Por isso, WER e Exact Word Accuracy expressam a mesma evidência em escalas complementares e não devem ser contabilizadas como provas independentes. Na comparação de qualidade, o par informativo é **Exact Word Accuracy** (rigor exato da palavra) em conjunto com **CER** (gravidade parcial do erro por caractere).

---

## 6. Tabela de Resultados

Resultados medidos na **NVIDIA L4** (fonte bruta: [`results/comparison_table.csv`](../results/comparison_table.csv)):

| Escala (60/20/20) | Modelo | CER (%) | WER (%) | Exact Word Acc (%) | Parâmetros | Tamanho (MB) | Tempo Treino (s) | Latência Média / p95 (ms) | Throughput (img/s) | VRAM Máx (MB) | Épocas (melhor/total) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: |
| 50k (30k/10k/10k) | `cnn_ctc` | 6,35 | 26,27 | 73,73 | 244 220 | 0,94 | 112,1 | 0,80 / 0,84 | 8 588,6 | 796,8 | 7/11 |
| 50k (30k/10k/10k) | `cnn_bigru_ctc` | 4,75 | 20,24 | 79,76 | 445 948 | 1,71 | 212,4 | 1,05 / 1,08 | 8 142,2 | 890,6 | 18/20 |
| 50k (30k/10k/10k) | `cnn_bilstm_ctc` | 4,72 | 19,71 | 80,29 | 511 996 | 1,97 | 203,2 | 1,27 / 1,33 | 7 728,8 | 898,8 | 15/19 |
| 50k (30k/10k/10k) | `v1_modelo78` (ref) | 8,26 | 26,01 | 73,99 | 18 934 364 | 72,24 | — | 1,77 / 1,82 | 6 335,6 | — | V1 |
| 150k (90k/30k/30k) | `cnn_ctc` | 4,59 | 19,46 | 80,54 | 244 220 | 0,94 | 601,0 | 0,82 / 0,87 | 8 529,6 | 796,8 | 17/20 |
| 150k (90k/30k/30k) | `cnn_bigru_ctc` | 3,65 | 15,56 | 84,44 | 445 948 | 1,71 | 598,5 | 1,08 / 1,12 | 8 131,8 | 890,6 | 15/19 |
| 150k (90k/30k/30k) | `cnn_bilstm_ctc` | 3,70 | 15,91 | 84,09 | 511 996 | 1,97 | 378,7 | 1,27 / 1,31 | 7 737,0 | 898,8 | 8/12 |
| 150k (90k/30k/30k) | `v1_modelo78` (ref) | 8,24 | 26,13 | 73,87 | 18 934 364 | 72,24 | — | 1,77 / 1,81 | 6 337,4 | — | V1 |
| 250k (150k/50k/50k) | `cnn_ctc` | 5,16 | 21,53 | 78,47 | 244 220 | 0,94 | 400,2 | 0,82 / 0,87 | 8 509,2 | 796,8 | 4/8 |
| 250k (150k/50k/50k) | `cnn_bigru_ctc` | 3,43 | 14,75 | 85,25 | 445 948 | 1,71 | 629,0 | 1,08 / 1,13 | 8 137,1 | 890,6 | 8/12 |
| 250k (150k/50k/50k) | `cnn_bilstm_ctc` | 3,34 | 14,28 | 85,72 | 511 996 | 1,97 | 842,6 | 1,28 / 1,30 | 7 738,7 | 898,8 | 12/16 |
| 250k (150k/50k/50k) | `v1_modelo78` (ref) | 8,29 | 26,20 | 73,80 | 18 934 364 | 72,24 | — | 1,78 / 1,82 | 6 316,1 | — | V1 |

---

## 7. Interpretação dos Resultados

### Respostas diretas às questões de investigação

1. **A camada recorrente melhora efetivamente o reconhecimento?**
   **Sim, de forma consistente em todas as escalas testadas.**
   - Na escala `50k`, a BiGRU reduz o CER em **1,60 p.p.** (de 6,35% para 4,75%) e sobe a exatidão de palavra em **+6,03 p.p.** (de 73,73% para 79,76%); a BiLSTM alcança **+6,56 p.p.** (80,29%).
   - Na escala `150k` (onde os três modelos convergiram de forma limpa sem paragem prematura), a BiGRU reduz o CER em **0,94 p.p.** (4,59% → 3,65%) e aumenta a exatidão em **+3,90 p.p.** (80,54% → 84,44%); a BiLSTM obtém **+3,55 p.p.** (84,09%).
   - Na escala `250k`, os modelos recorrentes atingem **85,25%** (BiGRU) e **85,72%** (BiLSTM). Parte da diferença absoluta face à `cnn_ctc` nesta escala (78,47%, +6,78 a +7,25 p.p.) é amplificada porque a `cnn_ctc` parou cedo por *early stopping* na época 8 (melhor época 4), ficando abaixo do seu próprio resultado na escala `150k` (80,54%). Mesmo comparando com o melhor resultado observado da CNN pura (80,54% em `150k`), os modelos recorrentes em `250k` mantêm um ganho claro de **+4,71 a +5,18 p.p.** em palavra exata e **−1,16 a −1,25 p.p.** em CER.

2. **A BiGRU consegue resultados semelhantes à BiLSTM com menor custo?**
   **Sim.** Em todas as escalas a diferença de qualidade entre BiGRU e BiLSTM é inferior a 0,55 p.p. em Exact Word Accuracy e a 0,10 p.p. em CER:
   - `50k`: BiLSTM +0,53 p.p. (80,29% vs 79,76%).
   - `150k`: BiGRU +0,35 p.p. (84,44% vs 84,09%).
   - `250k`: BiLSTM +0,47 p.p. (85,72% vs 85,25%).
   Em contrapartida, a BiGRU tem **12,9% menos parâmetros** (445 948 vs 511 996), ficheiro **13,2% mais pequeno** (1,71 MB vs 1,97 MB), **latência média 15–17% menor** (1,08 ms vs 1,28 ms em `250k`), **+5,1% de *throughput*** (8 137 vs 7 739 img/s) e gastou **25,3% menos tempo de treino** na escala `250k` (629,0 s vs 842,6 s, embora o número de épocas varie por *early stopping*).

3. **A CNN sem recorrência é suficientemente competitiva?**
   **É surpreendentemente forte face à V1, mas fica claramente atrás das versões recorrentes em precisão de palavra completa.** Na escala `150k`, a `cnn_ctc` (0,94 MB) atingiu **80,54%** de palavras exatas e **4,59%** de CER — superando a V1 original (72,24 MB, 73,87% / 8,24% CER) com **77× menos parâmetros**. Pode servir como opção minimalista em cenários de latência ultrabaixa (0,82 ms, 8 509 img/s), mas abdica de ~4 a 5 p.p. em exatidão de palavra completa face à BiGRU/BiLSTM.

4. **Qual modelo tem a melhor relação entre qualidade e eficiência?**
   **`CNN + BiGRU + CTC`.** Captura praticamente toda a vantagem de qualidade da recorrência bidirecional (+4 a +6 p.p. sobre a CNN pura) mantendo apenas 1,71 MB em disco, ~891 MB de VRAM de treino, 1,08 ms de latência média e mais de 8 100 img/s de *throughput*. Face à referência V1 (`modelo78.pt`), reduz o número de parâmetros em **42,5×**, reduz a latência em **39%**, aumenta o *throughput* em **28,8%** e melhora a exatidão de palavra completa em **+11,45 p.p.** (de 73,80% para 85,25% na escala `250k`).

5. **Qual modelo recomendar para a versão final do projeto?**
   - **Recomendação principal:** **`CNN + BiGRU + CTC`**, pelo equilíbrio consistente entre exatidão (`84,44%` em `150k`, `85,25%` em `250k`), velocidade de inferência (`1,08 ms`), dimensão reduzida (`1,71 MB`) e estabilidade de treino.
   - **Alternativa quando o único critério é máxima precisão:** **`CNN + BiLSTM + CTC`**, que obteve o melhor resultado absoluto na escala `250k` (`85,72%` Exact Word Acc / `3,34%` CER), pagando +0,20 ms de latência por imagem e +0,26 MB de tamanho em disco.

---

## 8. Análise Qualitativa (Escala 250k)

### Casos em que `CNN + CTC` falha, mas `BiGRU` e `BiLSTM` acertam

Na amostra de 200 previsões recolhida em `experiment_results.json`, ocorreram **12 palavras** em que a CNN pura falhou enquanto ambas as arquiteturas recorrentes transcreveram a palavra exata:

| Verdadeiro | `CNN + CTC` | `CNN + BiGRU + CTC` | `CNN + BiLSTM + CTC` | Padrão de erro corrigido |
| :--- | :--- | :--- | :--- | :--- |
| `MERCIER` | `MCRCIER` | `MERCIER` | `MERCIER` | Confusão `E → C` |
| `JAWAD` | `JAVAD` | `JAWAD` | `JAWAD` | Confusão `W → V` |
| `VIANNEY` | `YIANNEY` | `VIANNEY` | `VIANNEY` | Confusão `V → Y` |
| `RACHID` | `RALHID` | `RACHID` | `RACHID` | Confusão `C → L` |
| `JULES` | `UULES` | `JULES` | `JULES` | Confusão `J → U` |
| `BOUT` | `BROUTA` | `BOUT` | `BOUT` | Inserções espúrias (`R`, `A`) |
| `RICHARD` | `RICMARD` | `RICHARD` | `RICHARD` | Confusão `H → M` |
| `PERRIN-CARNET` | `PERRIN-ECARNET` | `PERRIN-CARNET` | `PERRIN-CARNET` | Inserção junto ao hífen |
| `SAUNIE` | `SAOAIE` | `SAUNIE` | `SAUNIE` | Degradação em sequência vocálica/nasal |
| `GODFREY` | `GODREY` | `GODFREY` | `GODFREY` | Omissão de `F` |
| `PAULINE` | `PAULNE` | `PAULINE` | `PAULINE` | Omissão de `I` |
| `ENZO` | `EMZO` | `ENZO` | `ENZO` | Confusão `N → M` |

Os erros corrigidos correspondem tipicamente a letras visualmente semelhantes (`E/C`, `W/V`, `V/Y`, `N/M`, `J/U`), omissões de caracteres finos (`I`, `F`) e inserções junto ao hífen (`PERRIN-CARNET`). O contexto bidirecional da BiGRU/BiLSTM ajuda a resolver estas ambiguidades locais.

### Exemplos de erros persistentes (primeiros 5 registados por modelo em `250k`)

- **`cnn_ctc`:** `MERCIER → MCRCIER`, `MATHILDE → MDTHILDE`, `DAAYRAL → DAAYKAL`, `JAWAD → JAVAD`, `AUMORTIER → DHMORTIER`
- **`cnn_bigru_ctc`:** `DAAYRAL → DAAYKAL`, `AUMORTIER → DUMORTIER`, `ALIARD → ALLARD`, `ERROUAN → ERROUANX`, `GOMILV → GOMILL`
- **`cnn_bilstm_ctc`:** `MATHILDE → MOTHILDE`, `DAAYRAL → DAAYKAL`, `AUMORTIER → DUMORTIER`, `ALIARD → AILARA`, `ERROUAN → ERROUANX`

Nomes raros ou ambíguos visualmente (como `DAAYRAL → DAAYKAL`, `AUMORTIER → DUMORTIER` e `ERROUAN → ERROUANX`) falham em ambos os modelos recorrentes, mostrando o limite da descodificação *greedy* CTC sem modelo de linguagem externo.

---

## 9. Limitações

- **Paragem prematura da `cnn_ctc` na escala `250k`:** O critério de *early stopping* (`patience=4`, `lr=1e-3`) terminou a `cnn_ctc` na época 8 (melhor época 4), degradando o resultado de teste face à escala `150k` (78,47% vs 80,54%). Uma *learning rate* menor ou maior paciência poderiam estabilizar a CNN pura nesta escala.
- **Execução única por configuração (*seed* `42`):** Os resultados refletem uma única semente aleatória, sem intervalos de confiança entre múltiplas repetições independentes.
- **Descodificação *greedy* CTC:** Não se utilizou *beam search* nem modelo de linguagem externo.
- **Sem *data augmentation*:** O pré-processamento manteve-se igual ao da V1 para isolar o efeito arquitetural; rotações ligeiras, distorção elástica e ruído permanecem como melhorias futuras.
- **Alfabeto restrito:** Amostras com espaços ou apóstrofos foram excluídas para compatibilidade com o alfabeto da V1 (`ABCDEFGHIJKLMNOPQRSTUVWXYZ-`).
- **Persistência no Google Drive:** A montagem do Google Drive falhou na sessão do Colab (`mount failed`), pelo que os ficheiros completos (incluindo *checkpoints* e `experiment_results.json` de 282 KB) permaneceram apenas no disco efémero da sessão L4; a tabela integral e as amostras qualitativas foram recolhidas diretamente do terminal antes do encerramento da sessão.

---

## 10. Conclusão Fundamentada

Os dados medidos respondem de forma clara à pergunta de investigação: **a adição de uma camada recorrente bidirecional compacta sobre a sequência horizontal melhora de forma consistente o reconhecimento de palavras manuscritas (+3,55 a +6,56 p.p. em Exact Word Accuracy e −0,94 a −1,60 p.p. em CER nas escalas com convergência completa), com um custo computacional reduzido em GPU moderna (+0,26 a +0,46 ms de latência por imagem, +0,77 a +1,03 MB em disco e ~100 MB de VRAM adicional).**

Com base nos resultados experimentais:
- As hipóteses **H1** e **H2** foram confirmadas.
- A hipótese **H3** verificou-se para os modelos recorrentes (`BiGRU`: 79,76% → 84,44% → 85,25%; `BiLSTM`: 80,29% → 84,09% → 85,72%), mas a `cnn_ctc` sofreu *early stopping* prematuro na escala `250k`.
- **`CNN + BiGRU + CTC`** é a arquitetura recomendada para a versão final do projeto por oferecer a melhor relação entre qualidade e eficiência (`85,25%` de palavras exatas, `3,43%` de CER, `1,71 MB` e `1,08 ms` de latência em L4). Caso se privilegie apenas o melhor score absoluto na maior escala, a **`CNN + BiLSTM + CTC`** lidera marginalmente (`85,72%` / `3,34%` CER).
