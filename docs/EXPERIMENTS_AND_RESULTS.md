# Experiência Comparativa e Resultados — Reconhecimento de Palavras Manuscritas (OCR)

## 1. Pergunta de Investigação

> **Em que medida a utilização de camadas recorrentes melhora o reconhecimento de palavras manuscritas, comparativamente com uma arquitetura CNN mais simples, e essa melhoria justifica o custo computacional adicional?**

---

## 2. Hipóteses Iniciais

Antes da recolha dos resultados experimentais, formularam-se três hipóteses testáveis:

- **H1 (Efeito da recorrência):** A introdução de uma camada recorrente bidirecional (BiGRU ou BiLSTM) sobre a sequência horizontal extraída pela CNN reduz o CER e aumenta a exatidão de palavra completa face ao modelo `CNN + CTC`, porque permite modelar contexto à esquerda e à direita em caracteres ambíguos ou ligados na caligrafia manuscrita.
- **H2 (BiGRU vs. BiLSTM):** A `CNN + BiGRU + CTC` atinge um desempenho próximo da `CNN + BiLSTM + CTC` com menor número de parâmetros, menor tamanho de *checkpoint* e menor tempo de treino, por não manter o estado de célula adicional da LSTM.
- **H3 (Escalabilidade com o volume de dados):** À medida que a dimensão do conjunto de dados aumenta (mantendo a divisão fixa 60/20/20 em escalas como 50k, 150k e 250k amostras), todos os modelos reduzem o erro, mas a diferença relativa entre a CNN pura e os modelos recorrentes pode estreitar-se ou manter-se consoante a capacidade do extrator convolucional.

A escolha final do modelo recomendado depende exclusivamente das medições obtidas na experiência, sem decisão prévia.

---

## 3. Descrição dos Três Modelos (e Referência V1)

Para isolar o efeito da camada recorrente, os três modelos partilham **exatamente o mesmo extrator convolucional (`CompactCNNBackbone`)**, o mesmo *dropout* (`0,1`), o mesmo classificador linear de saída (28 classes: `ABCDEFGHIJKLMNOPQRSTUVWXYZ-` + `blank=0`) e a mesma função de perda (`CTCLoss`).

| Modelo | Extrator CNN partilhado | Camada de sequência | Parâmetros treináveis | Tamanho aproximado |
| :--- | :--- | :--- | ---: | ---: |
| **Modelo 1 — `CNN + CTC`** | 4 blocos `Conv2d-BN-ReLU` + *pooling* assimétrico (`64×256 → T=64, C=128`) | Nenhuma | 244 220 | 0,94 MB |
| **Modelo 2 — `CNN + BiGRU + CTC`** | Idêntico ao Modelo 1 | 1 camada BiGRU (`hidden=128`, saída 256) | 445 948 | 1,71 MB |
| **Modelo 3 — `CNN + BiLSTM + CTC`** | Idêntico ao Modelo 1 | 1 camada BiLSTM (`hidden=128`, saída 256) | 511 996 | 1,97 MB |
| **Referência V1 (`modelo78.pt`)** | 2 blocos `Conv2d-BN-ReLU-MaxPool` (eixo vertical `T=16`, `input_size=4096`) | 2 camadas BiGRU (`hidden=512`) | 18 934 364 | 72,24 MB |

### Aproveitamento e preservação da V1

A implementação original da V1 (`ProjetoNotebook.ipynb` e `modelo78.pt`) foi mantida intacta como referência histórica e encapsulada em `RedeNeuronalV1` (`src/models.py`) apenas para avaliação no mesmo conjunto de teste. A análise da V1 revelou que a permutação `[N, C, H, W] → [N, H, C, W]` projetava a altura (`H=16`) como eixo temporal em vez da largura horizontal (`W`), originando 18,93 milhões de parâmetros (72,24 MB). Nos três novos modelos, a sequência é extraída horizontalmente (`T=64`) com dimensões moderadas, adequadas a treino e inferência numa NVIDIA RTX 3050 (4 GB VRAM) ou numa GPU T4 do Google Colab.

---

## 4. Metodologia Experimental

Para assegurar uma comparação justa e controlada (`src/dataset.py`, `src/train_eval.py`):

- **Base de dados e filtragem:** *Kaggle Handwriting Recognition Dataset*. Removem-se etiquetas vazias, `UNREADABLE` e `EMPTY`, normaliza-se para maiúsculas e retêm-se apenas amostras cujos caracteres pertencem ao alfabeto `ABCDEFGHIJKLMNOPQRSTUVWXYZ-` e cujo ficheiro de imagem existe com tamanho não nulo.
- **Divisão fixa 60/20/20 e estudo de escala:** O conjunto total válido é baralhado deterministicamente (`seed=42`) e particionado uma única vez em 60% treino, 20% validação e 20% teste. Para cada escala experimental (50k, 150k e 250k amostras totais), selecionam-se prefixos proporcionais (60/20/20) de cada partição:
  - **50k:** 30 000 treino / 10 000 validação / 10 000 teste.
  - **150k:** 90 000 treino / 30 000 validação / 30 000 teste.
  - **250k:** 150 000 treino / 50 000 validação / 50 000 teste.
  Este esquema garante ausência de fuga de dados entre partições e entre escalas, e expõe os três modelos exatamente às mesmas imagens.
- **Pré-processamento:** Redimensionamento para `64 × 256` píxeis, escala de cinza (`L`) e normalização linear para `[0, 1]` (`float32`).
- **Condições de treino:** *Seed* fixa (`42`), otimizador `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau` monitorizando `val_cer` (`factor=0,5`, `patience=2`), precisão mista (`AMP`), *gradient clipping* (`5,0`), `batch_size=64`, máximo de 20 épocas e *early stopping* com paciência de 4 épocas.
- **Benchmark de hardware:** Tempos de treino, latência de inferência (`batch=1`, 200 execuções após *warm-up* com `torch.cuda.synchronize()`), *throughput* (`batch=64`, 50 execuções) e pico de VRAM (`torch.cuda.max_memory_allocated()`) são medidos no mesmo equipamento.

---

## 5. Métricas

Avaliam-se nove métricas por modelo e por escala (`src/metrics.py`):

1. **CER (*Character Error Rate*):** Distância de edição de Levenshtein acumulada dividida pelo número total de caracteres de referência.
2. **WER (*Word Error Rate*):** Taxa de erro ao nível da palavra.
3. **Exatidão de palavra completa (*Exact Word Accuracy*):** Percentagem de imagens cuja palavra prevista coincide exatamente com a etiqueta de referência.
4. **Parâmetros treináveis:** Contagem total de pesos atualizáveis.
5. **Tamanho guardado em disco (MB):** Dimensão do ficheiro `.pt` (`state_dict`).
6. **Tempo total de treino (s):** Tempo de relógio até convergência ou *early stopping*.
7. **Latência de inferência (ms):** Média e percentil 95 (`p95`) por imagem (`batch=1`).
8. **Throughput (imagens/s):** Cadência de inferência em lote (`batch=64`).
9. **Memória GPU máxima utilizada (MB):** Pico de VRAM alocada durante o treino.

### Relação entre WER e Exatidão de Palavra Completa neste dataset

Como cada imagem do conjunto de dados contém **uma única palavra isolada**, qualquer divergência de um ou mais caracteres numa previsão conta como 1 palavra incorreta em 1 palavra de referência. Por consequência matemática direta:

$$\text{WER} = 1 - \text{Exact Word Accuracy}$$

Estas duas métricas transmitem exatamente a mesma informação em escalas complementares e não devem ser tratadas como evidências independentes. Na análise comparativa, o par realmente informativo ao nível da qualidade é **Exact Word Accuracy** (rigor ao nível da palavra inteira) combinado com **CER** (gravidade parcial dos erros por caractere).

---

## 6. Tabela de Resultados

> **Estado:** *A aguardar conclusão da execução completa no Google Colab (`notebooks/Experimento_Comparativo_OCR_Colab.ipynb`). Assim que os ficheiros `results/experiment_results.json` e `results/comparison_table.csv` forem gerados, esta secção será preenchida com os valores medidos exatos.*

| Escala (60/20/20) | Modelo | CER (%) | WER (%) | Exact Word Acc (%) | Parâmetros | Tamanho (MB) | Tempo Treino (s) | Latência Média / p95 (ms) | Throughput (img/s) | VRAM Máx (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 50k (30k/10k/10k) | `CNN + CTC` | *pendente* | *pendente* | *pendente* | 244 220 | 0,94 | *pendente* | *pendente* | *pendente* | *pendente* |
| 50k (30k/10k/10k) | `CNN + BiGRU + CTC` | *pendente* | *pendente* | *pendente* | 445 948 | 1,71 | *pendente* | *pendente* | *pendente* | *pendente* |
| 50k (30k/10k/10k) | `CNN + BiLSTM + CTC` | *pendente* | *pendente* | *pendente* | 511 996 | 1,97 | *pendente* | *pendente* | *pendente* | *pendente* |
| 150k (90k/30k/30k) | `CNN + CTC` | *pendente* | *pendente* | *pendente* | 244 220 | 0,94 | *pendente* | *pendente* | *pendente* | *pendente* |
| 150k (90k/30k/30k) | `CNN + BiGRU + CTC` | *pendente* | *pendente* | *pendente* | 445 948 | 1,71 | *pendente* | *pendente* | *pendente* | *pendente* |
| 150k (90k/30k/30k) | `CNN + BiLSTM + CTC` | *pendente* | *pendente* | *pendente* | 511 996 | 1,97 | *pendente* | *pendente* | *pendente* | *pendente* |
| 250k (150k/50k/50k) | `CNN + CTC` | *pendente* | *pendente* | *pendente* | 244 220 | 0,94 | *pendente* | *pendente* | *pendente* | *pendente* |
| 250k (150k/50k/50k) | `CNN + BiGRU + CTC` | *pendente* | *pendente* | *pendente* | 445 948 | 1,71 | *pendente* | *pendente* | *pendente* | *pendente* |
| 250k (150k/50k/50k) | `CNN + BiLSTM + CTC` | *pendente* | *pendente* | *pendente* | 511 996 | 1,97 | *pendente* | *pendente* | *pendente* | *pendente* |
| Referência V1 | `v1_modelo78` | *pendente* | *pendente* | *pendente* | 18 934 364 | 72,24 | — | *pendente* | *pendente* | — |

---

## 7. Interpretação e Análise Qualitativa

*A preencher após a execução no Google Colab, respondendo explicitamente às cinco questões:*

1. **A camada recorrente melhora efetivamente o reconhecimento?**
2. **A BiGRU consegue resultados semelhantes à BiLSTM com menor custo?**
3. **A CNN sem recorrência é suficientemente competitiva?**
4. **Qual modelo tem a melhor relação entre qualidade e eficiência?**
5. **Qual modelo recomendar para a versão final do projeto?**

*Incluirá também exemplos reais de palavras corretamente reconhecidas, casos em que a recorrência corrige erros da CNN pura e erros persistentes de cada modelo.*

---

## 8. Limitações

- **Descodificação *greedy* CTC:** Não se utilizou *beam search* nem modelo de linguagem externo, pelo que todos os modelos são avaliados apenas na sua capacidade visual-sequencial pura.
- **Sem *data augmentation*:** Manteve-se propositadamente o pré-processamento idêntico ao da V1 para isolar o impacto arquitetural, deixando o aumento de dados para iterações futuras.
- **Sensibilidade ao hardware de execução:** Os valores absolutos de latência, *throughput* e tempo de treino dependem da GPU utilizada (Google Colab T4 vs. NVIDIA RTX 3050 local); a comparação permanece válida porque os três modelos são medidos sempre no mesmo equipamento.
- **Alfabeto restrito:** Palavras com espaços ou apóstrofos no dataset original são filtradas para preservar compatibilidade direta com o alfabeto da V1 (`ABCDEFGHIJKLMNOPQRSTUVWXYZ-`).

---

## 9. Conclusão Fundamentada

*A redigir exclusivamente com base nos resultados experimentais medidos após a execução completa no Google Colab.*
