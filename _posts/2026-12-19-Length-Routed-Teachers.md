---
title: "[VLM] When the Crop View Becomes Privileged: rollout 길이로 teacher view를 라우팅하는 self-distillation"
---



# [VLM] When the Crop View Becomes Privileged: Length-Routed Teachers for High-Resolution Visual Self-Distillation

- paper: https://arxiv.org/pdf/2612.07441
- AAAI 2027 Workshop (GSR-VLM) accepted (인용수: 0회, '26-12-19 기준)
- 저자: Jongmok Kim, Junmo Koo, Haemoon Kim, Taehee Kim, Nojun Kwak (Hanwha Systems, Seoul National University)
- downstream task: High-Resolution VLM 학습 — OPSD(On-Policy Self-Distillation)로 reward 없이 고해상도 이미지 QA 능력 향상
- 주요 용어
  - **OPSD (On-Policy Self-Distillation)**: reward 없이 학습하는 방식. student가 스스로 rollout한 답변을, privileged view를 본 **동일 모델** teacher가 token 단위로 채점해 그 점수를 distill함
  - **privileged view**: teacher에게만 주어지는 특권적 입력. 여기서는 질의 대상(ground-truth box) 주변을 잘라낸 **crop**이 자연스러운 privileged view가 됨 (산만한 배경 제거)
  - **length routing**: batch 내 prompt를 student의 평균 rollout 길이 $\bar{\ell}_i = \frac{1}{n}\sum_j \ell_{ij}$ 기준으로 정렬해, 길이가 짧은 하위 35%만 crop teacher로, 나머지는 full-image teacher로 보내는 규칙
  - **crop ratio $s$**: 한 batch에서 crop teacher로 보내는 prompt 비율. $s=0$이면 S2VOPD(full-image only), $s=1$이면 전부 crop teacher
  - **outside-to-target ratio**: rollout이 crop window **밖** 영역을 언급한 횟수를 target 언급 횟수로 나눈 값. rollout이 길수록 이 비율이 커짐

# 1. Motivation

- VLM은 고해상도 이미지에서 여전히 약함 — 답이 작은 물체의 미세한 디테일이나, 그 물체와 장면 전체의 공간적 관계에 걸릴 때 특히 그러함
- reward-free 학습법인 **OPSD**: student가 답을 쓰고, 같은 모델이 privileged view를 받아 그 답의 token을 채점함
- 고해상도 학습 데이터는 보통 질의 대상 주변의 **box**를 포함함 → 이 box의 **crop**이 자연스러운 privileged view가 됨
  - crop은 산만한 배경을 잘라내므로, 같은 모델이 full-image보다 더 정확히 답함 (선행 연구들이 crop-conditioned teacher를 full-image student에 distill)
- **그런데 trade-off가 있음**: crop은 질문에 필요한 공간적 context도 함께 잘라냄
  - *하나의 target*에 대한 질문(색상, 속성 등)은 crop teacher가 정확도를 올림
  - *여러 영역의 관계*를 묻는 질문(상대 위치, cross-instance)은 crop teacher가 오히려 떨어뜨림 — teacher가 볼 수 없는 영역에 대해 student가 말한 내용을 채점해야 하기 때문
- 핵심 질문: **prompt마다 crop을 줄지 full-image를 줄지 어떻게 정할 것인가?**

짧은 rollout은 target에만 머무름 → crop teacher / 긴 rollout은 crop 밖 영역도 언급 → full-image teacher, Qwen3.5-4B 두 training prompt 예시

![](../images/2026-12-19/image-20261219173755686.png)

# 2. Contribution

- **length routing 제안**: teacher view를 prompt별로 고정하지 않고, student의 **rollout 길이**로 정함
  - 짧은 rollout은 target만 묘사하는 경향 → crop teacher
  - 긴 rollout은 crop 밖 영역도 함께 묘사하는 경향 → full-image teacher
  - rollout 길이는 학습 중 이미 계산되므로 **추가 forward pass가 전혀 없음** (free signal)
- Qwen3.5-2B/4B/9B에서 세 teacher 설정(full-image only, crop only, length routing) 중 length routing이 **8-benchmark 평균 최고** (+2.2 / +1.5 / +1.1 over full-image only)
- 공개 checkpoint인 S2VOPD, Vision-OPD도 상회
- rollout 길이가 "crop teacher를 신뢰해도 되는지"를 말해주는 신호임을 분석으로 입증 — random selection 및 다른 모든 selection 규칙을 상회

# 3. Related Work

- **Privileged self-distillation**: on-policy distillation은 student 자기 샘플에 token 단위 피드백을 줌(Agarwal et al. 2024). OPSD는 teacher를 privileged context를 받은 같은 모델로 둠. VLM용으로는 box-marked 이미지, 3D cue, degraded view 대비 clean 이미지, queried region crop 등이 teacher context로 쓰임
- **Selective supervision**: selected token/trajectory만 감독하거나(Liu et al. 2026), visual grounding 쪽으로 gradient를 steer하거나(Yoon et al. 2026), rollout을 필터링(Yu et al. 2025)함. GPD는 질문에 따라 teacher가 보는 3D cue를 고름. BAS-OPD는 selected rollout에만 crop-teacher distillation 적용
- length routing은 **무엇을(crop vs full)** student의 rollout 길이로 고르되, **모든 rollout을 distill**한다는 점에서 구분됨

# 4. Method

## 4.1 Preliminaries — S2VOPD baseline

- baseline **S2VOPD**는 teacher에게 추가 정보를 주는 대신, student의 입력을 **degrade**시켜 teacher-student gap을 만듦
- 각 training prompt마다 student는 degraded 이미지 위에서 $n=8$개 답을 rollout
  - degrade: downscale $U(0.3, 0.6)$, Gaussian noise $p=0.5$
- **EMA teacher**(rate 0.05)가 clean 원본 이미지 위에서 모든 student token을 채점
- student는 teacher에 대한 top-100 **Jensen-Shannon divergence** ($\alpha=0.5$)를 최소화

## 4.2 Length routing

- teacher에게 두 번째 view를 줌: ground-truth box를 포함하는 **이미지 가로·세로 절반 크기의 window** (upscaling 없음)
  - 위치는 box를 포함하는 window들 중 uniform하게 뽑음, prompt당 한 번
  - box가 window보다 큰 경우(7%)는 이미지 aspect ratio의 가장 작은 window를 사용
  - 이 view를 보는 teacher = **crop teacher**, S2VOPD teacher = **full-image teacher**
- **crop ratio $s$**: batch 내에서 crop teacher로 보내는 prompt 비율
  - prompt $i$의 rollout 길이 $\ell_{i1}, \dots, \ell_{in}$ (tokens), 평균 $\bar{\ell}_i = \frac{1}{n}\sum_j \ell_{ij}$
  - batch $B$ prompt 중 **$\bar{\ell}_i$가 짧은 하위 $\lceil sB \rceil$개**를 crop teacher로, 나머지를 full-image teacher로
  - $s=0.35$ 사용 (4B sweep에서 8-benchmark 평균 최고), 2B·9B에서는 재튜닝 없이 그대로 사용
- **질문 재작성**: crop은 box 영역에서 생성되므로 "이미지 왼쪽에"같은 구절이 crop에서는 다른 곳을 가리킴
  - 정규식 규칙으로 질문의 10%에서 이런 구절을 제거, object-relative 구절("뒤에 있는 사람")은 유지
  - 모든 run에 동일한 질문 사용

# 5. Experiments

## 5.1 Setup

- **학습**: Qwen3.5-2B/4B/9B (Qwen Team 2026)을 Vision-OPD-6K(Yuan et al. 2026)에서 학습 — ground-truth box가 있는 6,241 객관식 질문
  - 65 steps × 96 prompts (1 epoch), lr $2\times10^{-6}$ (10 warm-up), rollout 최대 1,024 tokens, H200 GPU 최대 4개
  - rollout은 temperature 1 샘플링, 평가는 greedy decoding (최대 4,096 tokens)
  - no-crop·crop-only 포함 모든 run이 동일 code·hyperparameter·seed(42) 사용
- **Benchmark (8종)**: V* (VP), ZoomBench (Zoom), V*, HR-Bench 4K/8K, TreeBench (Tree), MME-RealWorld EN/CN (MME, MME-CN)
  - x
  - sub-task별 그룹: **Local**(하나의 target), **Relational**(둘 이상 영역 관계), **General**(도메인별, MME-RealWorld)

## 5.2 Main results

- length routing이 2B/4B/9B 모두에서 세 teacher 설정 중 **8-benchmark 평균(ALL) 최고**
  - vs no crop($s=0$, full-image only): **+2.2 / +1.5 / +1.1**
  - vs crop only($s=1$): +0.7 / +2.1 / +1.2
  - 공개 S2VOPD(+2.3 / +2.2), Vision-OPD(+2.9 / +1.7)도 상회 (4B/9B)
- **group별**: crop의 Local 이득(+1.9/+1.5/+2.4)을 유지하면서 Relational을 crop-only 위로 올림 (2B·4B에서 +3.2/+2.4, 9B는 -0.6)
- **benchmark별**: V* (+6.3/+3.1/+3.7), ZoomBench (+3.1/+4.4/+3.6)에서 가장 크게 상승 — crop-only도 이득 보는 벤치마크

Qwen3.5 2B/4B/9B에서 Base / no crop / crop only / length routing의 8-benchmark + Local/Rel/Gen/ALL 비교

![](../images/2026-12-19/image-20261219174946788.png)

## 5.3 Effect of crop ratio

- 4B에서 $s$를 0→1로 sweep (length routing 사용)
  - ALL: $s=0$에서 71.4 → $s=0.35$에서 **72.9** (peak) → $s=1$에서 70.7
  - Local: 짧은 prompt의 1/3~1/2이 crop을 쓰기 시작할 때만 상승(+1.5~+1.8 at $s=.35$-$.45$), 그 이상은 이득 없음
  - Relational: 긴 rollout까지 crop으로 가면서 꾸준히 하락 (+2.4 at $s=.35$ → -3.2 at $s=1$)
- → crop의 이득은 **짧은 rollout prompt**에 집중되고, 비용은 긴 것에서 커짐

crop ratio $s$ 0→1 sweep, ALL/Local/Relational/General의 no-crop 대비 변화량, 4B

![](../images/2026-12-19/image-20261219175143601.png)

## 5.4 Selection rule ablation

- 4B, crop ratio ≈ 0.35에서 "무엇을 crop teacher로 보낼지"의 다른 기준들과 비교
  - Random(72.09), Hard ≤2/8 correct(71.25), Easy ≥5/8(72.19), Question type(72.69), Visual attention(71.95), Per rollout(72.54), Absolute length cut(72.13)
  - **length routing (batch rank): 72.87로 최고**, Relational도 75.24로 가장 높음
- 모든 규칙이 Local은 no-crop(75.97) 위로 올리지만, Relational에서 갈림 — Question type(73.73)과 length routing(75.24)만 Relational을 끌어올림

4B selection rule별 Local/Rel/Gen/ALL 비교 — Random, Hard, Easy, Question type, Visual attention, Per rollout, Absolute, Length routing

![](../images/2026-12-19/image-20261219175252534.png)

# 6. Analysis — 왜 rollout 길이가 신호인가

## 6.1 References outside the crop

- rollout이 crop window **밖**을 target 대비 얼마나 자주 언급하는지 두 척도로 측정
  - **spatial rule**: "top-right corner" 같은 구절을 $3\times3$ grid cell에 매핑
  - **visual judge**: Qwen3-VL-32B-Instruct가 box·window가 그려진 이미지를 보고 각 참조가 어디를 가리키는지 라벨링 (두 척도 둘 다 걸친 713 span에서 72% 일치)
- **outside-to-target ratio가 rollout 길이 quintile에서 짧은 것→긴 것으로 약 3배 상승** (rule·judge 모두)
  - crop-routed prompt는 더 쉽고 색/텍스트 질문이 많아 difficulty·question type 혼입 우려 → 18 group(6 질문 유형 × 3 난이도)으로 통제해도, 긴 half가 18 group 중 16(rule)/17(judge)에서 outside-to-target ratio가 더 높음

rollout 길이 quintile Q1~Q5별 outside-to-target ratio, rule 8-rollout / judge 1-rollout

![](../images/2026-12-19/image-20261219175427337.png)

## 6.2 Teacher scores by region

- 동일 rollout을 base Qwen3.5-4B에 teacher-force, 한 번은 full image로 한 번은 crop으로 채점
- window **밖**을 가리키는 token: crop teacher가 mean log-prob를 **.40** 낮춤 (vs full-image teacher)
- window **안**을 가리키는 token: 차이 **.12**로 훨씬 작음
- → crop teacher는 자기가 볼 수 없는 영역에 대한 참조를 신뢰성 있게 채점 못함. 긴 rollout이 그런 참조를 가장 많이 담으므로 **긴 rollout은 full-image teacher로 보내는 게 안전**

# 7. Conclusion & Limitations

- queried region의 crop을 OPSD teacher의 privileged view로 사용하는 것을 연구 — 하나의 target 질문엔 정확도를 올리나 HR-Bench cross-instance 질문엔 떨어뜨림
- **length routing**: teacher view를 student의 rollout 길이로 prompt마다 선택하는 free proxy
  - 세 teacher 설정 중 8-benchmark 평균 최고, 모든 scale에서
  - 긴 rollout은 crop 밖을 더 자주 참조하고, 그 영역에서 crop teacher가 student를 과도하게 낮게 채점함

## Takeaways

- **"teacher가 무엇을 보는가"를 학습 중 공짜로 얻는 신호(rollout 길이)로 prompt마다 라우팅**한다는 발상이 깔끔함 — 추가 forward pass·label·추론 비용 전무
- crop teacher의 trade-off(Local↑ / Relational↓)를 정면으로 측정하고, 그 경계를 rollout 길이로 긋는다는 구조가 설득력 있음
- 이득은 모든 scale에서 +1~+2pp 수준으로 크지 않고, 9B에서는 Relational이 오히려 -0.6으로 뒤집힘 — 모델이 커질수록 crop teacher 신뢰 구간이 달라질 수 있음
- $s=0.35$를 4B에서 튜닝해 2B·9B에 그대로 적용 — scale별 최적 비율은 열려 있음
- 분석에 visual judge로 32B 모델을 쓰고 ground-truth box가 있는 데이터셋(Vision-OPD)에 의존 — box 없는 일반 데이터로의 확장은 미해결
