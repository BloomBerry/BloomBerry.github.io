---
title: "[LLM] Gated DeltaNet: Mamba2의 gating과 DeltaNet의 delta rule을 합친 linear attention"
---



# [LLM] Gated DeltaNet: Mamba2의 gating과 DeltaNet의 delta rule을 합친 linear attention

- paper: https://arxiv.org/pdf/2412.06464
- github: https://github.com/NVlabs/GatedDeltaNet
- ICLR 2025 accepted (인용수: 775회, '26-12-02 기준)
- 저자: Songlin Yang (MIT CSAIL), Jan Kautz, Ali Hatamizadeh (NVIDIA)
- downstream task: Linear RNN / linear Transformer 기반 language modeling (commonsense reasoning, in-context retrieval, length extrapolation, long-context understanding)
  - softmax attention의 $O(L^2)$ 비용을 피하는 고정 크기 state 기반 sequence model. 약점은 retrieval·long-context에서의 memory 관리
- 주요 용어
  - **Gated update rule (Mamba2)**: $\mathbf{S}_t=\alpha_t\mathbf{S}_{t-1}+\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$. data-dependent scalar $\alpha_t\in(0,1)$로 **모든** key-value association을 균일하게 decay $\to$ 빠른 memory erasure는 되지만 선택적 수정은 불가
  - **Delta rule (DeltaNet)**: $\mathbf{S}_t=\mathbf{S}_{t-1}(\mathbf{I}-\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\intercal)+\beta_t\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$. 현재 key에 묶인 옛 value $\boldsymbol{v}^{\text{old}}_t=\mathbf{S}_{t-1}\boldsymbol{k}_t$를 지우고 새 value로 (soft) 교체. writing strength $\beta_t\in(0,1)$. 선택적 수정은 되지만 한 번에 key 하나만 건드려 대량 삭제가 느림
  - **Gated delta rule**: 둘을 합친 제안 업데이트
    $$\mathbf{S}_t=\mathbf{S}_{t-1}\big(\alpha_t(\mathbf{I}-\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\intercal)\big)+\beta_t\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$$
    $\alpha_t\to0$이면 memory 즉시 clear, $\alpha_t\to1$이면 pure delta rule
  - **Chunkwise parallel form + WY representation**: sequence를 크기 $C$의 chunk로 나눠 chunk 내부는 matmul로 병렬, chunk 간은 recurrent로 처리하는 hardware-efficient 학습 알고리즘. Householder 행렬 누적곱을 WY / UT transform으로 압축해 tensor core 활용
  - **Gated DeltaNet-H1 / H2**: Gated DeltaNet + SWA(H1), Mamba2 + Gated DeltaNet + SWA(H2) 를 층마다 interleave한 hybrid 아키텍처

# 1. Motivation

- Linear Transformer는 학습 시 병렬, 추론 시 $O(1)$ memory로 효율적이지만 **retrieval·long-context 테스크에서 Transformer에 크게 밀림**
  - linear attention = outer-product 기반 key-value association memory. 저장 가능한 직교 key-value 쌍 수가 차원 $d_k$로 **bounded** $\to$ sequence 길이가 차원을 넘으면 "memory collision"이 불가피, exact retrieval 실패

- 기존 두 갈래의 해법과 한계
  1. **Gating (Mamba2, GLA 등)**: $\alpha_t$로 전체 state를 decay
     - 모든 association이 같은 비율로 잊혀짐 $\to$ 특정 association만 잊는 targeted forgetting 불가, memory 활용 비효율
  2. **Delta rule (DeltaNet)**: 현재 key의 value만 선택적으로 교체
     - synthetic in-context retrieval에선 강하지만, 한 step에 key-value 하나만 수정 $\to$ context switch 시 옛 정보를 빠르게 지우지 못함
     - 결과적으로 real-world 테스크에서는 성능이 moderate (robust한 memory-clearing 메커니즘 부재)

- 관찰: 두 메커니즘은 **상보적** — gating은 빠른 erasure, delta rule은 targeted update. 하나로 합치면 둘의 장점을 동시에 얻을 수 있음
  - 남은 과제는 이걸 **hardware-efficient하게** 학습하는 것

# 2. Contribution

1. **Gated delta rule**: gating과 delta rule을 통합한 단순한 state update rule 제안. online learning 관점(adaptive weight decay가 들어간 test-time SGD)으로 해석 제공
2. **Hardware-efficient chunkwise 학습 알고리즘**: DeltaNet의 WY-representation 기반 병렬화(Yang et al., 2024b)를 gating term까지 확장. chunkwise parallelism 유지
3. **Gated DeltaNet 아키텍처**: 1.3B / 100B token 동일 조건에서 Mamba2, DeltaNet을 language modeling, commonsense reasoning, in-context retrieval, length extrapolation, long-context understanding 전반에서 일관되게 능가
4. **Hybrid 아키텍처 (H1, H2)**: SWA 및 Mamba2 layer와 결합해 학습 throughput과 성능을 동시에 개선

# 3. Preliminary

## 3.1 Mamba2: Linear Attention with Decay

- Vanilla linear attention: $\mathbf{S}_t=\mathbf{S}_{t-1}+\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$, $\boldsymbol{o}_t=\mathbf{S}_t\boldsymbol{q}_t$. 병렬형 $\mathbf{O}=(\mathbf{Q}\mathbf{K}^\intercal\odot\mathbf{M})\mathbf{V}$
- Mamba2는 decay 추가: $\mathbf{S}_t=\alpha_t\mathbf{S}_{t-1}+\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$
  - 누적 decay $\gamma_j=\prod_{i=1}^j\alpha_i$로 병렬형 $\mathbf{O}=((\mathbf{Q}\mathbf{K}^\intercal)\odot\Gamma)\mathbf{V}$, $\Gamma_{ij}=\gamma_i/\gamma_j$ ($i\ge j$) — SSD(state space duality)
  - $\gamma$가 data-independent면 RetNet, Lightning-Attention으로 환원
- **Chunkwise training**: recurrent form은 병렬성 부족, parallel form은 $O(L^2)$ $\to$ chunk 단위로 나눠 chunk 내부는 matmul, chunk 간 state는 recurrent 전달
  $$\mathbf{S}_{[t+1]}=\overrightarrow{\mathbf{S}_{[t]}}+\mathbf{V}_{[t]}^\intercal\overrightarrow{\mathbf{K}_{[t]}},\quad \mathbf{O}_{[t]}=\overleftarrow{\mathbf{Q}_{[t]}}\mathbf{S}_{[t]}^\intercal+(\mathbf{Q}_{[t]}\mathbf{K}_{[t]}^\intercal\odot\Gamma_{[t]})\mathbf{V}_{[t]}$$
  - 화살표는 chunk의 첫/끝 위치로 decay를 맞춘 변수. Mamba2의 SSD 분해와 사실상 동일

## 3.2 DeltaNet: Linear Attention with Delta Rule

- Delta rule은 현재 key의 옛 value $\boldsymbol{v}^{\text{old}}_t=\mathbf{S}_{t-1}\boldsymbol{k}_t$를 지우고, $\boldsymbol{v}^{\text{new}}_t=\beta_t\boldsymbol{v}_t+(1-\beta_t)\boldsymbol{v}^{\text{old}}_t$를 씀
  $$\mathbf{S}_t=\mathbf{S}_{t-1}(\mathbf{I}-\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\intercal)+\beta_t\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$$
  - transition이 generalized Householder 행렬 $(\mathbf{I}-\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\intercal)$인 1차 linear recurrence
  - ($\beta_t\in(0,2)$로 두면 negative eigenvalue로 state tracking 능력 확보 가능 — footnote)
- **Chunkwise parallel form**: Householder 누적곱을 **WY representation**으로 $\mathbf{P}_{[t]}=\mathbf{I}-\mathbf{W}_{[t]}^\intercal\mathbf{K}_{[t]}$, $\mathbf{H}_{[t]}=\mathbf{U}_{[t]}^\intercal\mathbf{K}_{[t]}$로 압축
  - **UT transform**: $\mathbf{T}_{[t]}=[\mathbf{I}+\text{strictLower}(\text{diag}(\beta_{[t]})\mathbf{K}_{[t]}\mathbf{K}_{[t]}^\intercal)]^{-1}\text{diag}(\beta_{[t]})$, $\mathbf{W}=\mathbf{T}\mathbf{K}$, $\mathbf{U}=\mathbf{T}\mathbf{V}$
  - 최종:
    $$\mathbf{S}_{[t+1]}=\mathbf{S}_{[t]}+(\mathbf{U}_{[t]}-\mathbf{W}_{[t]}\mathbf{S}_{[t]}^\intercal)^\intercal\mathbf{K}_{[t]},\quad \mathbf{O}_{[t]}=\mathbf{Q}_{[t]}\mathbf{S}_{[t]}^\intercal+(\mathbf{Q}_{[t]}\mathbf{K}_{[t]}^\intercal\odot\mathbf{M})(\mathbf{U}_{[t]}-\mathbf{W}_{[t]}\mathbf{S}_{[t]}^\intercal)$$
  - matmul 위주라 tensor core 최적화 가능

# 4. Gated Delta Networks

## 4.1 Gated Delta Rule

$$\mathbf{S}_t=\mathbf{S}_{t-1}\big(\alpha_t(\mathbf{I}-\beta_t\boldsymbol{k}_t\boldsymbol{k}_t^\intercal)\big)+\beta_t\boldsymbol{v}_t\boldsymbol{k}_t^\intercal$$

- gating term $\alpha_t\in(0,1)$은 adaptive memory 관리, delta 구조는 key-value association 학습 담당

**Online learning 관점 (Liu et al., 2024 framework)**

LA / Mamba2 / Longhorn / DeltaNet / Gated DeltaNet의 online learning objective와 online update 비교

![](../images/2026-12-02/image-20261202170928641.png)

- state update = online learning 문제의 **closed-form 해**
  - 대부분 linear RNN은 $\lVert\mathbf{S}_t-\mathbf{S}_{t-1}\rVert$ regularization으로 memory 유지 $\to$ state가 saturate되면 여러 정보의 superposition이 되어 retrieval이 어려움
  - Mamba2와 Gated DeltaNet은 $\alpha_t$로 regularization을 완화 $\to$ 선택적 forgetting으로 irrelevant 정보 필터링
  - LA / Mamba2는 단순 negative inner-product loss $-\langle\mathbf{S}_t\boldsymbol{k}_t,\boldsymbol{v}_t\rangle$, Longhorn / DeltaNet은 regression objective $\lVert\mathbf{S}_t\boldsymbol{k}_t-\boldsymbol{v}_t\rVert^2$ $\to$ (gated) delta rule이 associative recall에서 Mamba2보다 우월함을 시사
- **Test-time SGD 관점**: delta rule = $\mathcal{L}(\mathbf{S}_t)=\frac12\lVert\mathbf{S}_t\boldsymbol{k}_t-\boldsymbol{v}_t\rVert^2$에 대한 SGD 한 step ($\beta_t$ = adaptive learning rate)
  - gated delta rule은 여기에 **adaptive weight decay** $\alpha_t$를 추가한 것. 동시대 Titans도 test-time SGD에 weight decay를 넣어 효과를 보임

## 4.2 Case Study: Single Needle in a Haystack (S-NIAH)

RULER S-NIAH-1/2/3에서 1.3B DeltaNet / Mamba2 / Gated DeltaNet zero-shot 비교

![](../images/2026-12-02/image-20261202171101785.png)

세 가지 관찰:
- **Decay hurts memory retention** (S-NIAH-1, 반복되는 synthetic context): DeltaNet은 전 길이에서 거의 완벽. Mamba2는 2K 넘어서 급락(4K 65.4, 8K 30.4) — 과거 정보를 너무 빨리 decay. Gated DeltaNet은 delta rule 덕분에 하락이 완만(8K 91.8)
- **Gating facilitates filtering** (S-NIAH-2/3, real-world essay context): 고정 state에서 clearance가 없으면 memory collision. DeltaNet은 긴 길이에서 급락(S-NIAH-2 8K 14.4). gating 있는 Mamba2·Gated DeltaNet이 더 잘 버팀
- **Delta rule helps memorization** (S-NIAH-3, value가 UUID): Mamba2는 빠르게 무너짐(4K 4.6), Gated DeltaNet은 2K 84.2 vs Mamba2 47.6 $\to$ delta rule의 memorization 능력 확인

## 4.3 Hardware-efficient Chunkwise Training

- 식 (10)을 chunk 내에서 전개하면 $\mathbf{F}^r_{[t]}$(Householder × decay 누적곱)와 $\mathbf{G}^r_{[t]}$로 분해
  - $\mathbf{F}^r_{[t]}=\gamma^r_{[t]}\mathbf{P}^r_{[t]}=\overleftarrow{\mathbf{P}^r_{[t]}}$ — decay는 scalar라 밖으로 빠짐
  - $\mathbf{G}^r_{[t]}=\sum_i\frac{\gamma^r_{[t]}}{\gamma^i_{[t]}}\tilde{\boldsymbol{u}}^i_{[t]}\boldsymbol{k}^{i\intercal}_{[t]}$ — DeltaNet의 $\boldsymbol{u}$ 재귀에 decay ratio를 끼워넣은 형태 (Appendix A에서 귀납법으로 증명)
- UT transform에 $\Gamma_{[t]}$만 추가:
  $$\widetilde{\mathbf{U}_{[t]}}=\big[\mathbf{I}+\text{strictLower}(\text{diag}(\beta_{[t]})(\Gamma_{[t]}\odot\mathbf{K}_{[t]}\mathbf{K}_{[t]}^\intercal))\big]^{-1}\text{diag}(\beta_{[t]})\mathbf{V}_{[t]}$$
- 최종 chunkwise 업데이트 — Mamba2가 linear attention을 확장한 방식 그대로 DeltaNet 알고리즘에 decay 화살표를 붙임:
  $$\mathbf{S}_{[t+1]}=\overrightarrow{\mathbf{S}_{[t]}}+\big(\widetilde{\mathbf{U}_{[t]}}-\overleftarrow{\mathbf{W}_{[t]}}\mathbf{S}_{[t]}^\intercal\big)^\intercal\overrightarrow{\mathbf{K}_{[t]}}$$
  $$\mathbf{O}_{[t]}=\overleftarrow{\mathbf{Q}_{[t]}}\mathbf{S}_{[t]}^\intercal+(\mathbf{Q}_{[t]}\mathbf{K}_{[t]}^\intercal\odot\mathbf{M})\big(\widetilde{\mathbf{U}_{[t]}}-\overleftarrow{\mathbf{W}_{[t]}}\mathbf{S}_{[t]}^\intercal\big)$$
- 핵심: gating 추가가 알고리즘 구조를 거의 안 바꿈 $\to$ throughput 오버헤드가 marginal

## 4.4 Gated DeltaNet & Hybrid Models

Gated DeltaNet-H1/H2 hybrid 구성 및 Gated DeltaNet block design

![](../images/2026-12-02/image-20261202171521657.png)

- **Token mixer block**: Llama macro architecture(token mixer + SwiGLU MLP)에서 self-attention을 gated delta rule로 교체
  - $\boldsymbol{q},\boldsymbol{k},\boldsymbol{v}$: linear proj $\to$ short convolution $\to$ SiLU, $\boldsymbol{q},\boldsymbol{k}$엔 L2 norm (학습 안정성)
  - $\alpha,\beta$: linear proj만 ($\alpha$는 Mamba2 parameterization)
  - 출력은 normalization + output gating 후 output projection (RetNet 스타일)
- **Hybrid models**: linear transformer는 local shift/비교 모델링과 고정 state로 인한 retrieval에 한계 $\to$ Griffin, Samba처럼 SWA와 결합
  - **H1**: Gated DeltaNet + SWA
  - **H2**: Mamba2 + Gated DeltaNet + SWA

# 5. Experiments

## 5.1 Setup

- Baselines: RetNet, HGRN2, Mamba, Mamba2, Samba, DeltaNet, Transformer++
- 동일 조건: **1.3B 파라미터, FineWeb-Edu 100B token**
  - AdamW, peak lr 4e-4, weight decay 0.1, grad clip 1.0, cosine schedule + 1B token warm-up, batch 0.5M token
  - Llama2 tokenizer (vocab 32,000), training length 4K, Samba와 hybrid는 SWA window 2K

## 5.2 Language Modeling & Commonsense Reasoning

1.3B 모델 Wiki/LMB ppl 및 zero-shot commonsense reasoning 비교

![](../images/2026-12-02/image-20261202171917876.png)

- Recurrent 모델 중 Gated DeltaNet이 ppl·Avg acc 모두 최고 (Mamba2 대비 Avg +0.43pp, DeltaNet 대비 +3.18pp)
- Hybrid로 가면 더 개선: H1 56.40, H2 56.18 (둘 다 Transformer++ 52.25, Samba 54.00 상회)
  - Avg는 H1이 근소하게 높지만 Wiki ppl은 H2가 최저(15.91)

## 5.3 In-context Retrieval on Real-world Data

SWDE/SQuAD/FDA/TriviaQA/NQ/Drop recall-intensive 테스크, 입력 2K로 truncate

![](../images/2026-12-02/image-20261202171950305.png)

- Linear recurrent 모델은 Transformer와 큰 격차(30.6 vs 37.0). hybrid는 오히려 pure attention을 능가(H2 40.1)
- DeltaNet은 synthetic retrieval에선 강하지만 real-world에선 Mamba2보다 낮음(26.2 vs 29.8) — S-NIAH-2/3 관찰과 일관
- Gated DeltaNet이 둘 다 넘지만 Table 2보다 margin이 작음 $\to$ instruction tuning 안 된 소형 LM의 repetition error가 주 오류 원인이고, 이는 update rule과 무관해서

## 5.4 Length Extrapolation

GovReport/QMSum/NarrativeQA/Qasper/CodeParrot/PG19에서 4K~20K 길이별 perplexity

![](../images/2026-12-02/image-20261202172029146.png)

- 최대 20K token까지 6개 long-context 벤치마크에서 외삽 평가
- RNN 모델 중 Gated DeltaNet이 전반적으로 가장 낮은 perplexity. 결과가 mixed한 구간도 있지만 상대적으로 robust $\to$ 더 나은 memory 관리
- Hybrid는 attention이 local context를 맡아 recurrent 부분의 memory 부담을 줄여 추가 개선

## 5.5 Long Context Understanding (LongBench)

LongBench 14개 테스크: Single/Multi-Doc QA, Summarization, Few-shot, Code

![](../images/2026-12-02/image-20261202172105722.png)

- Recurrent 중 Gated DeltaNet이 Avg 16.6으로 Mamba2(13.5) 대비 +3.1pp
  - 특히 single-doc QA(NQA 14.1, QQA 14.0, MFQ 23.3), few-shot ICL(TRC 30.0, SSM 23.0), Code(LCC 18.7, RBP 22.1)에서 강함 $\to$ retrieval, in-context learning, state tracking 능력
- H2가 전체 최고 18.4. Transformer++(11.0)는 오히려 최하위권

## 5.6 Training Throughput

단일 H100에서 1.3B 모델 학습 throughput, 2K×16 ~ 16K×2

![](../images/2026-12-02/image-20261202172138282.png)

- Gated delta rule은 원래 delta rule 대비 오버헤드가 marginal $\to$ Gated DeltaNet ≈ DeltaNet throughput
- 둘 다 Mamba2보다 2-3K tokens/sec 느림 (더 expressive한 transition matrix 때문)
- Transformer++는 2K context에서 Flash-Attention-2 덕에 최고지만 길이가 늘수록 급락 (16K×2에서 ~26K tok/s)
- SWA 2K를 섞은 hybrid가 standalone mixer보다 빠름: Samba > Mamba, H1·H2 > Gated DeltaNet. **H1은 짧은 sequence 포함 전 길이에서 높은 throughput 유지** (~52-55K tok/s)

## 5.7 Ablation (Appendix B.2)

400M/15B token Gated DeltaNet block 구성요소 ablation

![](../images/2026-12-02/image-20261202172236940.png)

- Short conv, output gate가 중요(빼면 Acc −1.10pp / −1.80pp). output norm은 marginal
- **L2 normalization이 핵심** (L1이면 PPL 30 이상으로 악화), feature map 선택은 영향이 작지만 SiLU가 일관되게 best
- Head dim 128이 성능-연산 trade-off 최적 (256은 근소 개선)

500M/15B hybrid layer 순서 ablation

![](../images/2026-12-02/image-20261202172339027.png)

- Hybrid 순서: **Mamba2 + Gated DeltaNet + SWA** 가 Avg 48.73으로 최고 (다른 순서 47.54~47.92) $\to$ H2의 구성 근거

# 6. Conclusion & Limitations

- **요약**: gating(빠른 erasure)과 delta rule(targeted update)을 합친 gated delta rule로 Mamba2보다 나은 key-value association 학습, DeltaNet보다 adaptive한 memory clearance를 달성. WY-representation 기반 chunkwise 알고리즘을 확장해 hardware-efficient 학습 가능. hybrid(H1/H2)는 throughput과 성능 모두 추가 개선
- **한계 (저자 언급 + 본문에서 드러난 점)**
  - 순수 recurrent 모델은 여전히 real-world retrieval에서 Transformer에 큰 격차(Table 4: 30.6 vs 37.0) $\to$ 결국 SWA hybrid가 필요
  - Mamba2 대비 학습 throughput 2-3K tok/s 손해
  - Length extrapolation 결과는 mixed. 20K보다 더 긴 sequence는 future work
  - 실험이 1.3B / 100B token 규모에 한정. instruction tuning 안 된 소형 모델이라 repetition error가 retrieval 비교를 흐림
  - Delta rule 자체의 이론적 한계와 expressiveness 확장(negative eigenvalue, Householder 다중곱, TTT/Titans 류 nonlinear regression)은 related work로만 언급 — 결합 가능하다고만 주장

## Takeaways

- "gating vs delta rule"을 대립이 아닌 **상보 관계**로 보고 $\alpha_t$ 하나를 곱해 통합한 게 핵심. 수식 변화는 최소, 효과는 S-NIAH에서 명확히 분리되어 보임 (retention / filtering / memorization)
- Online learning·test-time SGD 관점에서 gated delta rule = **regression loss + adaptive weight decay** — Titans 등 test-time training 계열과 같은 계보로 읽힘
- Gating이 scalar라 chunkwise 알고리즘에 decay 화살표만 붙이면 되어 DeltaNet과 사실상 같은 throughput — "알고리즘적으로 공짜인 개선"
- 실전 결론은 hybrid: Mamba2 + Gated DeltaNet + SWA(H2)가 retrieval·LongBench에서 Transformer++와 Samba를 모두 넘음. 이후 Qwen3-Next 등 hybrid linear attention 모델에 채택된 배경이 되는 논문
