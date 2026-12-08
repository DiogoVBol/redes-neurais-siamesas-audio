# Biometria de Voz com Redes Neurais Siamesas

**MAT02048 — Redes Neurais Artificiais | Projeto Orientado (Grupo 07)**  
**Integrantes:** Diogo Bolzan, Eduardo Garcez, Gabriel Netto e João Arend

---

## Sobre o Projeto

Este projeto investiga a tarefa de **verificação de locutor (*speaker verification*, 1:1)**: dadas duas gravações de áudio, prever se ambas pertencem à mesma pessoa. Diferentemente de sistemas de reconhecimento automático de fala (ASR) ou de síntese de voz (TTS), o objetivo é capturar a identidade vocal do falante independentemente do texto pronunciado.

O trabalho compara um método de referência sem treinamento neural (**Cepstral + Cosseno**) com uma **Rede Neural Siamesa baseada em CNN** treinada com *Triplet Margin Loss*, realizando dois experimentos controlados sobre a margem da perda e a dimensionalidade do *embedding*.

---

## Arquivos do Repositório

- [`resposta_revisado.ipynb`](./resposta_revisado.ipynb) — Notebook completo com pré-processamento, construção de *triplets* e pares, modelo de referência cepstral, CNN siamesa, experimentos controlados, métricas e relatório final.
- [`Apresentacao_Biometria_Voz_Grupo07_alternativa.pptx`](./Apresentacao_Biometria_Voz_Grupo07_alternativa.pptx) — Apresentação de slides do projeto.

---

## Dataset e Protocolo Experimental

- **Base de dados:** [RAVDESS (Zenodo)](https://zenodo.org/records/1188976) — somente gravações de **fala** (licença CC BY-NC-SA 4.0).
  - **24 atores** (12 homens com IDs ímpares, 12 mulheres com IDs pares)
  - **1.440 gravações WAV** (60 por ator)
  - **2 frases fixas** e **8 emoções**
- **Divisão disjunta por locutor (*Open-Set*) e balanceada por gênero:**
  - **Treino:** 16 atores (960 gravações)
  - **Validação:** 4 atores (240 gravações)
  - **Teste:** 4 atores inéditos (240 gravações)
- **Construção de *triplets* e pares:**
  - **Frases sempre diferentes:** tanto em pares positivos (mesma pessoa) quanto negativos (pessoas diferentes), evitando que o modelo compare palavras em vez da identidade vocal.
  - **Pares negativos do mesmo gênero:** impede atalhos triviais baseados na diferença média de frequência fundamental entre vozes masculinas e femininas.
- **Configuração de execução (`MODO_RAPIDO = False`):**
  - 10 épocas de treinamento com **2.048 *triplets* por época**.
  - **1.000 pares fixos** de validação (seleção da melhor época e do limiar de decisão) e **1.000 pares fixos** de teste.

---

## Pré-processamento e Arquitetura

- **Pré-processamento do sinal:** conversão para mono a 16 kHz, redução de silêncios nas extremidades, janela fixa de 3 segundos (com preenchimento quando necessário), extração de **espectrograma Mel com 64 bandas**, conversão para dB e normalização aproximada para `[0, 1]`.
- **Baseline (Cepstral + Cosseno):** Transformada Discreta do Cosseno (DCT) sobre o espectrograma Mel (inspirada em MFCC), resumo por média e desvio padrão dos 20 primeiros coeficientes ao longo do tempo, padronização estimada exclusivamente no conjunto de treino e comparação por similaridade de cosseno (**0 parâmetros treináveis**).
- **CNN Siamesa (`CNNEmbeddingVoz`):**
  - 3 blocos convolucionais (`Conv2d`: `1 → 32 → 64 → 128`, *kernel* 3×3) com `BatchNorm2d`, `ReLU` e `MaxPool2d(2)`, seguidos de `AdaptiveAvgPool2d((4, 4))`.
  - Projeção MLP (`2048 → 128 → dim`) com `ReLU` e `Dropout(0.20)`, seguida de normalização L2 na saída.
  - Treinamento com `TripletMarginLoss(p=2)` e otimizador `AdamW` (`weight_decay=1e-4`).

---

## Experimentos Controlados e Resultados (Teste)

Foram conduzidos dois experimentos controlados mantendo fixos partições, pares de validação/teste, semente e orçamento por época:

1. **Experimento 1 — Margem da *Triplet Loss* (dimensão 64):** comparação entre margens `0,15`, `0,30` (original) e `0,45`.
2. **Experimento 2 — Dimensão do *Embedding* (margem `0,30`):** comparação entre `32`, `64` (original) e `128` dimensões.

| Modelo | ROC-AUC | EER aprox. | Acurácia | FAR | FRR | Parâmetros | Tempo (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1. Cepstral + cosseno (Baseline) | **0,758** | **0,317** | **0,681** | **0,070** | 0,568 | 0 | 0,00 |
| 2. CNN Original (Dim 64, Margem 0,30) | 0,636 | 0,409 | 0,589 | 0,446 | 0,376 | 363.648 | 54,50 |
| 3. Experimento 1: Margem 0,15 | 0,609 | 0,424 | 0,577 | 0,426 | 0,420 | 363.648 | 58,40 |
| 4. Experimento 1: Margem 0,45 | 0,691 | 0,374 | 0,629 | 0,252 | 0,490 | 363.648 | 56,70 |
| 5. Experimento 2: Embedding Dim 32 | 0,508 | 0,492 | 0,495 | 0,690 | **0,320** | 359.520 | 65,10 |
| 6. Experimento 2: Embedding Dim 128 | 0,691 | 0,370 | 0,631 | 0,352 | 0,386 | 371.904 | 56,60 |

---

## Principais Conclusões e Limitações

- **Desempenho comparativo:** nenhuma configuração da CNN superou o *baseline* cepstral (`ROC-AUC = 0,758`, `EER = 0,317`). Entre as CNNs, margem `0,45` e dimensão `128` alcançaram o maior `ROC-AUC` (`0,691`), com o menor `EER` obtido na dimensão `128` (`0,370`). Já margem `0,15` e dimensão `32` degradaram o desempenho (com dimensão `32` próxima do acaso, `ROC-AUC = 0,508`).
- **Limitações metodológicas:**
  - Base reduzida (24 atores no total; apenas 4 no conjunto de teste), com fala ensaiada em 2 frases fixas e emoções atuadas.
  - Preenchimento com zeros nas bordas da janela de 3 segundos nos espectrogramas.
  - Apenas uma execução por configuração, sem repetição com múltiplas sementes para isolar variância de treinamento, além de diferença no estado inicial do gerador aleatório entre a CNN original e as funções dos experimentos.
- **Nota de segurança:** este projeto tem caráter estritamente acadêmico. Medidas de similaridade de voz não constituem protocolo criptográfico nem oferecem proteção contra gravações reproduzidas (*replay attacks*) ou vozes sintéticas (*spoofing*).

---

## Como Executar

1. Abra [`resposta_revisado.ipynb`](./resposta_revisado.ipynb) no **Google Colab** (preferencialmente com GPU T4).
2. Execute as células em sequência: na primeira execução, o notebook baixa automaticamente o conjunto de fala do RAVDESS (~215 MB) a partir do Zenodo com verificação de integridade via MD5.
