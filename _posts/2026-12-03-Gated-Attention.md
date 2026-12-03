---
title: "[LLM] Gated Attention: SDPA 출력에 sigmoid gate 하나로 non-linearity·sparsity·attention-sink 제거"
---



# [LLM] Gated Attention: SDPA 출력에 sigmoid gate 하나로 non-linearity·sparsity·attention-sink 제거

- paper: https://arxiv.org/pdf/2505.06708
- github: https://github.com/qiuzh20/gated_attention
- models: https://huggingface.co/QwQZh/gated_attention
- NeurIPS 2025 accepted (oral) (인용수: 459회, '26-12-02 기준)
- 저자: Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, Fei Huang, Suozhi Huang, Dayiheng Liu, Jingren Zhou, Junyang Lin (Qwen Team, Alibaba Group / Univ. of Edinburgh / Stanford / MIT / Tsinghua)
- downstream task: LLM pretraining architecture (softmax attention layer 설계) — language modeling PPL, MMLU, GSM8k, HumanEval, Hellaswag, C-eval/CMMLU, RULER long-context
- 주요 용어
  - **Gating mechanism**: 입력 $Y$를 다른 입력 $X$로 계산한 score로 modulate. $Y'=g(Y,X,W_\theta,\sigma)=Y\odot\sigma(XW_\theta)$. 기본 설정은 head-specific, multiplicative, sigmoid ($X$는 pre-norm 후 hidden state)
  - **Gating position $G_1\sim G_5$**: $G_1$ = SDPA 출력 직후(concat 전), $G_2$ = value proj 후, $G_3$ = key proj 후, $G_4$ = query proj 후, $G_5$ = 최종 dense output $W_O$ 후
  - **Attention sink**: 의미 없는 첫 token에 attention score가 비정상적으로 몰리는 현상. 이 논문은 첫 token attention 비율 **F-Attn**으로 측정
  - **Massive activation**: hidden state에 나타나는 극단적으로 큰 값. 각 layer 출력 최대 activation **M-Act**로 측정
  - **NS-sigmoid (Non-Sparse)**: $\text{NS-sigmoid}(x)=0.5+0.5\cdot\text{sigmoid}(x)\in[0.5,1]$. non-linearity는 유지하고 sparsity만 제거한 통제 실험용 gate

# 1. Motivation

- Gating은 LSTM, Highway Network부터 SSM, linear attention, softmax attention(Forgetting Transformer)까지 널리 쓰이지만, **gating 자체의 효과를 분리해서 본 연구는 드묾**
  - 다른 구조적 요소와 confound됨. 예) Switch Heads는 sigmoid gating으로 top-K head expert를 고르는데, 저자 실험상 **expert 1개로 줄여도 성능 이득이 유지** $\to$ routing이 아니라 gate가 value 출력을 modulate하는 것 자체가 이득의 원천 (Appendix A.1)
  - NSA(Native Sparse Attention)도 gating의 기여와 sparse attention 설계의 기여를 분리하지 않음
  
  $\to$ 표준 softmax attention에서 **gating의 위치/형태별 효과를 체계적으로 ablation**하고, 왜 효과가 있는지 메커니즘을 규명

Left: gating 위치 $G_1$~$G_5$, Middle: 위치별 15B MoE PPL/MMLU 비교, Right: 1.7B dense 3.5T token 학습 loss — gate가 loss spike 완화

![](../images/2026-12-03/image-20261203121357480.png)

# 2. Contribution

1. **대규모 체계적 비교**: 15B MoE(15A2B) 및 1.7B dense 모델로 **30개 이상의 gating 변형**을 최대 3.5T token까지 학습해 비교
2. **핵심 발견**: SDPA 출력 뒤 **head-specific sigmoid gate($G_1$)** 가 가장 효과적 — 최대 PPL 0.2 감소, MMLU 2 point 향상. 학습 안정성 향상(loss spike 거의 제거), 더 큰 learning rate 허용, scaling 개선
3. **메커니즘 규명**: 효과의 두 요인
   - **Non-linearity**: $W_V$와 $W_O$ 연속 linear layer가 이루는 low-rank mapping 사이에 비선형성 추가
   - **Sparsity**: query-dependent하고 sparse한 gating score가 SDPA 출력을 modulate
4. **Attention-sink-free**: sparse gating이 attention sink와 massive activation을 제거하고, long-context extrapolation(RULER)에서 10 point 이상 개선. attention-sink-free 모델 공개

# 3. Gated-Attention Layer

## 3.1 Preliminary: Multi-Head Softmax Attention

- QKV projection: $Q=XW_Q,\ K=XW_K,\ V=XW_V$
- SDPA: $\text{Attention}(Q,K,V)=\text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$
- Multi-head concat: $\text{MultiHead}(Q,K,V)=\text{Concat}(\text{head}_1,\dots,\text{head}_h)$
- Final output layer: $O=\text{MultiHead}(Q,K,V)W_O$

Left: layer별 첫 token attention 비율 — baseline 평균 46.7% vs gate 4.8%, Right: layer 21/23 attention map — baseline layer 21의 첫 token 0.83 vs gate 0.04

![](../images/2026-12-03/image-20261203143811867.png)

## 3.2 Gating Mechanism 설계 공간

$$Y'=g(Y,X,W_\theta,\sigma)=Y\odot\sigma(XW_\theta)$$

- gating score $\sigma(XW_\theta)$가 dynamic filter 역할 — $Y$의 feature를 선택적으로 보존/삭제
- 다섯 축으로 탐색:
  1. **Position**: $G_1$(SDPA 출력), $G_2$/$G_3$/$G_4$(V/K/Q 후), $G_5$(dense output 후)
  2. **Granularity**: Headwise(head당 scalar 하나) vs Elementwise(차원별 score)
  3. **Head-Specific vs Head-Shared**: head별 별도 score vs head 간 공유
  4. **Multiplicative vs Additive**: $Y'=Y\cdot\sigma(X\theta)$ vs $Y'=Y+\sigma(X\theta)$
  5. **Activation**: sigmoid vs SiLU (SiLU는 unbounded라 additive에만 사용). 분석용으로 Identity, RMSNorm도

# 4. Experiments

## 4.1 Setup

- **MoE**: 15B total / 2.54B activated (15A2B), 128 expert, top-8 softmax gating, fine-grained expert, global-batch LBL(Load Balancing Loss), z-loss. GQA attention
- **Dense**: 1.7B (28 / 48 layer)
- 데이터: 3.5T 고품질 token 서브셋 (multilingual, math, general knowledge), context 4096, AdamW
- gating의 파라미터·FLOPs는 작아서 **wall-time latency 증가는 2% 미만**
- 평가: Hellaswag, MMLU, GSM8k, HumanEval, C-eval, CMMLU (few-shot) + 다양한 도메인 held-out PPL

## 4.2 MoE 모델 결과

- MoE-15A2B, 400B token, max LR 2e-3, global bsz 1024, 100k step
- 공정 비교를 위해 파라미터 확장 baseline 추가: kv head 증가($k=8$), query head 증가($q=48$), expert 추가

15A2B MoE 400B token에서 gating 위치·granularity·head-specific·multiplicative·activation 변형 비교

![](../images/2026-12-03/image-20261203144813272.png)

- **(i) SDPA·value 출력 gating이 효과적**: $G_1$(PPL 6.026 $\to$ 5.761), $G_2$(5.820). 파라미터를 더 많이 쓰는 확장 baseline(최대 400M 추가)보다 우위. $G_3$, $G_4$, $G_5$는 효과 미미
- **(ii) Head-specific이 중요**: headwise $G_1$은 **1.6M 파라미터만 추가**하고도 PPL 5.792. head 간 공유(row 12, 13)는 개선 폭 감소
- **(iii) Multiplicative 선호**: additive(row 14)도 baseline보다는 낫지만 multiplicative보다 열세
- **(iv) Sigmoid가 더 좋음**: best 설정(row 5)의 activation을 SiLU로 바꾸면(row 15) 개선 폭 감소
- 정리: head별로 다른 score만 받으면 granularity와 activation 선택의 영향은 상대적으로 작음

## 4.3 Dense 모델 결과

- gating 사용 시 FFN width를 줄여 파라미터 수 동일하게 맞춤
- 학습 안정성 탐색을 위해 layer 수 증가, max LR 증가, batch size 증가 설정 추가

1.7B dense, 28/48 layer, 400B~3.5T token, LR·batch 변화에 따른 baseline vs SDPA gating

![](../images/2026-12-03/image-20261203145502872.png)

- **(i) 다양한 설정에서 일관된 이득**: 모델 구성(row 1 vs 2, 5 vs 8), 학습 데이터(3.5T: HumanEval +3.65pp, row 3 vs 4), hyperparameter(row 11 vs 13) 전반
- **(ii) 안정성 향상 & scaling 용이**: 3.5T 설정에서 loss spike 크게 감소 (Figure 1 right)
  - max LR을 올리면 baseline은 수렴 문제(row 6: PPL 9.195, row 12: 발산). sandwich norm은 수렴은 복구하지만 개선은 미미
  - gating 모델은 LR을 올리면 오히려 성능 향상 (1T: MMLU 56.47, GSM8k 39.73)
- 결론: **"gate가 더 큰 batch·LR로 안정적 학습을 가능하게 해 성능을 끌어올림"**

# 5. Analysis: Non-Linearity, Sparsity, Attention-Sink-Free

## 5.1 Non-linearity가 Low-Rank Mapping의 표현력을 높임

비선형성 augmentation 변형 비교: sigmoid gate, additive SiLU, GroupNorm(RMSNorm), SiLU only, identity additive

![](../images/2026-12-03/image-20261203145618216.png)

- head $k$, token $i$의 출력:
  $$o^k_i=\Big(\sum_{j=0}^{i}S^k_{ij}\cdot X_jW^k_V\Big)W^k_O=\sum_{j=0}^{i}S^k_{ij}\cdot X_j(W^k_VW^k_O)$$
  - $W^k_VW^k_O$는 $d_k<d_{\text{model}}$이라 **하나의 low-rank linear mapping**으로 합쳐짐. GQA에서는 $W_V$가 그룹 내 head 간 공유돼 표현력이 더 떨어짐
- 두 linear mapping 사이에 비선형성을 넣는 두 가지 방법:
  $$\text{(7)}\quad o^k_i=\Big(\sum_j S^k_{ij}\cdot\text{Non-Linearity-Map}(X_jW^k_V)\Big)W^k_O$$
  $$\text{(8)}\quad o^k_i=\text{Non-Linearity-Map}\Big(\sum_j S^k_{ij}\cdot X_jW^k_V\Big)W^k_O$$
  - $G_2$ gating = 식 (7), $G_1$ gating / group norm = 식 (8)
  - $G_5$($W_O$ 뒤)가 효과 없는 이유도 설명됨 — $W_V$와 $W_O$ 사이 비선형성 부족을 해결 못 함

- 파라미터가 거의 없는 head별 RMSNorm(row 5)도 PPL 크게 감소

- $G_1$에 SiLU만(파라미터 0, row 6): PPL 소폭 감소, 벤치마크는 거의 그대로

- additive gate에서 SiLU 제거(row 7) $\to$ 이득 감소

  $\to$ 효과의 상당 부분은 **$W_V$–$W_O$ 사이 비선형성**에서 오지만, $G_1$과 $G_2$의 성능 차이는 비선형성만으로 설명 안 됨 $\to$ sparsity 분석으로

## 5.2 Gating이 Input-Dependent Sparsity를 도입

gating 방식별 평균 gate score, M-Act(최대 activation), F-Attn(첫 token attention), PPL/벤치마크

![](../images/2026-12-03/image-20261203150152995.png)

SDPA elementwise / value elementwise / SDPA head-shared gate score 분포 — 대부분 0.5 미만, SDPA 출력 gate가 0 근처에 가장 집중

![](../images/2026-12-03/image-20261203150209073.png)

- **(i) 효과적인 gate score는 sparse**: SDPA 출력 gate(element/head-wise)의 평균 score가 가장 낮고(0.116), 분포가 0 근처에 집중 — 가장 좋은 성능과 일치

- **(ii) Head-specific sparsity 중요**: head 간 공유 시 score 증가(0.271), 이득 감소 $\to$ head마다 입력의 다른 측면을 포착한다는 기존 연구와 일치

- **(iii) Query-dependency 중요**: value gate($G_2$, 0.221)는 SDPA gate보다 score가 높고 성능도 낮음
  - SDPA gate score는 **현재 query** token의 hidden state에서 계산(식 8, $X_i$ 의존), value gate는 과거 key/value token에서 계산(식 7, $X_j$ 의존)
  
    $\to$ **sparse gating이 현재 query와 무관한 context 정보를 필터링**한다고 해석
  
  - 검증: zero-init 학습 파라미터($q\times d_k$)로 만든 **input-independent gate**(row 6)는 비선형성 덕에 baseline보단 낫지만 score가 높고(0.335) 이득 작음
  
- **(iv) 덜 sparse하면 더 나쁨**: NS-sigmoid(row 7, score $[0.5,1]$)는 비선형성은 있지만 sparsity를 없애 이득이 sigmoid보다 열세(PPL 5.900 vs 5.761)

## 5.3 SDPA Output Gating이 Attention Sink를 줄임

- 가설: input-dependent sparsity가 현재 query와 무관한 context를 걸러 attention sink를 완화
- 관찰 (Table 4, Figure 2):
  - **(i)** $G_1$의 head/element-wise query-dependent sigmoid gate가 첫 token attention을 크게 줄이고(F-Attn 0.467 $\to$ 0.048) massive activation도 감소(M-Act 1053 $\to$ 94)
  - **(ii)** head-shared 또는 value gate($G_2$)는 massive activation은 줄이지만(286, 125) **attention sink는 그대로**(0.301, 0.297) $\to$ **massive activation은 attention sink의 필요조건이 아님**
  - **(iii)** input-dependency를 줄이거나(row 6) NS-sigmoid로 sparsity를 줄이면(row 7) massive activation과 attention sink 모두 심화
- **학습 안정성 해석**: SDPA 출력 sparsity가 massive activation을 줄임 $\to$ BF16 학습의 수치 오차에 덜 민감
  - massive activation은 주로 초기 layer(예: layer 5~6)의 FFN 출력에서 발생해 residual stream으로 전파 $\to$ sandwich norm이 FFN 출력에 LayerNorm을 걸어 안정성을 높이는 것과 같은 맥락

## 5.4 SDPA Output Gating이 Context Length Extension을 도움

- 3.5T token 모델의 RoPE base를 10k $\to$ 1M으로 올리고 32k 길이 80B token 추가 학습 $\to$ 32k 모델. 이어서 **YaRN으로 128k까지 확장**, RULER로 평가

RULER에서 4k~128k 길이별 baseline vs SDPA-Gate, YaRN 확장 전후

![](../images/2026-12-03/image-20261203160112239.png)

- **(i)** 32k 학습 길이 내에선 gate가 baseline을 소폭 상회 $\to$ 학습 길이 내에서는 attention sink가 long-context 성능을 크게 해치지 않을 수 있음
- **(ii)** YaRN으로 128k 확장 시 둘 다 원래 32k 범위에서 하락하지만, gate 모델은 하락 폭이 훨씬 작음 (32k: −41.56 vs −6.89)
- **(iii)** 64k/128k에서 gate 모델이 크게 우위 (64k +29.09pp, 128k +27.17pp)
- 해석 (가설): baseline은 attention score 분포 조절을 attention sink에 의존 $\to$ YaRN처럼 RoPE base를 training-free로 바꾸면 sink 패턴이 적응 못 해 성능 급락. gate 모델은 input-dependent gating score로 정보 흐름을 제어해 이런 변화에 robust

## 5.5 Appendix 추가 분석

Switch Head 변형 비교 — Switch v 1top1 = v Headwise Gate

![](../images/2026-12-03/image-20261203160454138.png)

- **Switch Head (A.1)**: expert 수/활성 수를 바꾼 Switch Head 변형 중 **Switch v 1top1**(3M 파라미터, PPL 5.808, MMLU 59.32)이 PPL·벤치마크 모두 최고 $\to$ 사실상 value 출력에 sigmoid gate를 씌운 것과 동일. 성능의 주 원인은 routing이 아니라 **gating 자체**

layer별 gating 전후 SDPA 출력 평균 절댓값 — 전 0.71, 후 0.05, baseline 0.04

![](../images/2026-12-03/image-20261203160757234.png)

threshold 1e-2/1e-3 이하 SDPA 출력 비율 — gating 후 sparsity 급증, 평균 gate score를 곱한 경우보다도 큼

![](../images/2026-12-03/image-20261203160833521.png)

- **Sparse gating score (A.2)**: gating 후 hidden state 평균이 0.71 $\to$ 0.05로 감소해 baseline(0.04)과 비슷 $\to$ gate가 attention sink와 비슷한 "irrelevant 정보 필터링" 역할을 대신하는 것으로 해석
  - threshold 1e-2 기준 sparsity: gate 전 0.03 $\to$ 후 0.44 (평균 gate score만 곱하면 0.33) $\to$ 단순 스케일링이 아니라 **sparse한 score 분포** 자체가 sparsity를 키움

gating 설정별 layer-wise massive activation과 attention sink 비교

![](../images/2026-12-03/image-20261203161049044.png)

- **Layerwise (A.3)**: baseline은 6번째 layer FFN 출력에서 massive activation이 생기고 그 layer부터 attention sink 발생. SDPA gate는 어떤 layer에서도 뚜렷한 sink 없음

SDPA 출력 gate 변형별 layer-wise gate score 분포 — head-shared, 최소값 제약 등

![](../images/2026-12-03/image-20261203161614784.png)

- **Gate score 분포 (A.4)**: head 간 공유를 강제하면 대부분 layer의 score가 증가 $\to$ head마다 필요한 sparsity가 다름
- **Clipping (A.5)**: attention/FFN 출력을 residual에 넣기 전 (−clip, clip)으로 자르는 실험(clip 300, 100) — LR 8e-3에서 여전히 수렴 실패 $\to$ pre-norm 불안정성은 residual의 큰 activation만으로 설명되지 않음

# 6. Conclusion & Limitations

- **요약**: 15B MoE, 1.7B dense, 최대 3.5T token으로 30개 이상 변형을 비교해 **SDPA 출력 뒤 head-specific sigmoid gate**가 가장 효과적임을 보임. 이 단순한 수정이 non-linearity 강화, input-dependent sparsity 도입, attention sink 제거, 학습 안정성 향상, context length extension 개선을 동시에 가져옴. 최초의 attention-sink-free 모델 공개
- **저자가 밝힌 한계**
  - Non-linearity가 attention dynamics와 전체 학습 과정에 주는 넓은 영향은 충분히 탐구되지 않음
  - Attention sink 제거가 long-context extension 성능을 올린다는 관찰은 있지만, sink가 길이 일반화에 어떻게 영향을 주는지에 대한 **엄밀한 이론적 설명은 없음**
  - Sparsity–massive activation–attention sink 간 상호작용은 더 깊고 큰 모델에서 추가 연구 필요 (A.3)
  - Pre-norm 학습 불안정의 근본 원인은 여전히 미해결 (A.5)

## Takeaways

- **"gate 하나 = 파라미터 확장보다 낫다"**: headwise $G_1$은 1.6M 파라미터 추가만으로 400M 추가한 expert 확장보다 PPL이 낮음. latency 증가 2% 미만이라 실전 채택 비용이 거의 없음
- 효과를 **non-linearity**($W_V W_O$ low-rank mapping 깨기)와 **query-dependent sparsity**로 깔끔하게 분해한 통제 실험 설계(RMSNorm, SiLU-only, input-independent gate, NS-sigmoid)가 이 논문의 진짜 가치
- Attention sink는 softmax가 "아무것도 안 보기"를 표현하기 위해 첫 token을 쓰레기통으로 쓰는 현상인데, sparse gate가 그 역할을 직접 대신하니 sink가 사라짐 — 그리고 sink 의존도가 낮을수록 RoPE 변경(YaRN)에 robust
- 학습 안정성 측면에서는 massive activation 억제 $\to$ 더 큰 LR 허용이 핵심. 대규모 pretraining 레시피에 바로 넣을 수 있는 실용적 수정
