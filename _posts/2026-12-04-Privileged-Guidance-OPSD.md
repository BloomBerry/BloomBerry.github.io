---
title: "[LLM] Privileged Information Does Not Guarantee Privileged Guidance: On-Policy Self-Distillation의 정답 풀이는 정말 전달되는가"
---



# [LLM] Privileged Information Does Not Guarantee Privileged Guidance: Auditing On-Policy Self-Distillation for Reasoning Models

- paper: https://arxiv.org/pdf/2611.16064
- arXiv preprint (Work in progress, 인용수: 0회, '26-12-04 기준)
- 저자: Haoyi Qiu (UCLA, Meta 인턴), Akshat Agarwal (Meta Superintelligence Labs)
- downstream task: Reasoning model 학습을 위한 On-Policy Self-Distillation (OPSD)
  - 수학 추론 (AIME 2024/2025/2026, HMMT Nov 2025 / Feb 2026) 및 코딩 (LiveCodeBench v6, CodeContests)
- 주요 용어
  - **On-Policy Self-Distillation (OPSD)**: student가 스스로 생성한 rollout $\hat{y} \sim p_S(\cdot \mid x)$ 의 각 prefix에서, student의 frozen copy인 teacher $p_T$ 가 **privileged information**(정답 풀이 $y^\star$)을 추가로 보고 next-token target을 제공하는 학습. 손실은 clipped forward-KL: $$\mathcal{L}_{\text{OPSD}}(\theta;\mathcal{B}) = \frac{1}{\sum_{i\in\mathcal{B}}|\hat{y}_i|}\sum_{i\in\mathcal{B}}\sum_{n=1}^{|\hat{y}_i|} D\big(p_T(\cdot \mid x_i, y_i^\star, \hat{y}_{i,<n}) \,\|\, p_S(\cdot \mid x_i, \hat{y}_{i,<n})\big)$$
  - **privileged information / solution**: student에게는 숨기고 teacher에게만 주어지는 worked solution $y^\star$. 핵심 질문은 "student의 성능 향상이 정말 이 정답 풀이 때문인가"
  - **reasoning arbitrage**: 성능 향상이 정답 풀이가 아니라 **teacher의 thinking mode**에서 나오는 현상. Thinking-ON teacher로 Thinking-OFF rollout/evaluation을 지도할 때 가장 큰 gain이 나며, 정답 풀이 없는 problem-only teacher도 비슷하거나 더 나음
  - **4단계 audit (Source / Encoding / Transmission / Expression)**: 정답 풀이가 student로 전달되기까지의 병목을 네 단계로 분해. (1) teacher가 풀이를 쓸 수 있는가, (2) 그 결과 token target이 유용한가, (3) student가 그 target에서 배우는가, (4) 풀이 없이도 그 행동을 발현하는가

# 1. Motivation

- **OPSD의 전제**: teacher가 정답 풀이($y^\star$)라는 privileged information을 보고 student의 매 rollout prefix마다 dense next-token supervision을 준다. Outcome-based RL(verifiable reward)과 달리 모든 위치에서 학습 신호를 공급함
- 그런데 OPSD는 하나의 privileged model에게 **solver, evaluator, teacher** 세 역할을 동시에 요구함
  - 풀이로 문제를 푼다(solve) $\ne$ student의 오류를 인식한다(recognize)
  - 오류를 인식한다 $\ne$ 유용한 token target을 만든다
- 더 중요한 혼란 요인: teacher의 **thinking mode**(Qwen3의 thinking block ON/OFF) 역시 student gain에 영향을 준다. 따라서 "gain이 정답 풀이 덕분"이라고 말하려면 thinking mode를 통제해야 함
- 저자들의 질문: **정확도가 올랐다는 사실만으로 "privileged solution의 추론이 student에게 전달되었다"고 말할 수 있는가?** $\to$ 네 단계로 쪼개 감사(audit)

Qwen3-1.7B/4B/8B에서 teacher·student thinking mode factorial — Thinking-ON teacher가 Thinking-OFF 생성을 개선하며, 정답 풀이 유무보다 thinking mode가 gain을 좌우함을 보이는 핵심 그림

![](../images/2026-12-04/image-20261204013432831.png)

- 핵심 관찰 (Figure 1): 4B·8B에서 가장 큰 sustained gain은 **Thinking-ON teacher + Thinking-OFF rollout + Thinking-OFF evaluation** 조합에서 발생
  - Step 100 Thinking-OFF 평가에서 problem-only teacher가 privileged-solution teacher보다 mean Avg@12가 **+1.36pp (1.7B), +15.21pp (4B), +8.60pp (8B)** 높음 (1.7B은 신뢰구간이 0 포함)

# 2. Contribution

- OPSD의 gain을 **Source → Encoding → Transmission → Expression** 4단계로 분해하고, 각 단계에 맞춘 matched comparison으로 감사
- **reasoning arbitrage** 현상을 규명: 성능 향상은 정답 풀이가 아니라 teacher의 thinking mode를 따라감. 정답 없는 problem-only teacher가 privileged teacher를 자주 따라잡거나 능가함
- teacher가 정답 풀이로 **문제를 풀고(RQ1 Source) 오류 후 복구(recovery)는 되지만, 오류 인식(error recognition)은 안 되고, token target이 correct trajectory를 선호하지도 않음(RQ2 Encoding)**을 정량적으로 보임
- 반복 학습(RQ3 Transmission)은 student 사정권 안의 성공을 더 자주 만들 뿐 새로운 성공을 열지 못하며, 학습한 correction은 free generation에서 신뢰성 있게 발현되지 않음(RQ4 Expression)
- 교훈: **정확도 gain만으로는 privileged solution의 추론 전달을 입증할 수 없다.** 향후 평가는 "정답 풀이가 동일 학습 대비 무엇을 더하는지"를 측정해야 함

# 3. Experimental Setup

- **Models**: Qwen3-1.7B, 4B, 8B. Thinking block ON/OFF를 teacher·rollout·evaluation 각각 독립적으로 설정
- **Data**: 주 학습은 OpenThoughts(OT)의 수학 subset (정제 후 2,242 문제, 3,200 OT 예제). 추가로 Hendrycks MATH Level 5(HM)로 hard problem 감사. GPT-5.6-Sol로 문제·정답 정합성 검증
- **Training**: Standard OPSD는 Zhao et al.(2026a)을 veRL로 재구현. student의 LoRA만 업데이트, teacher/student 동일 Base 체크포인트에서 시작. 문제당 최대 1,024 token rollout, FKL clip 0.05, batch 32, 100 updates, 3 seeds
- **Evaluation**: 5개 수학 벤치(AIME 2024–2026, HMMT Nov 2025 / Feb 2026)에서 **정답 풀이 없이** Avg@12 (38,912-token cap). 코딩은 LiveCodeBench v6 + held-out CodeContests를 execution 채점
- Retention 분석용으로 OLMo-3-7B-Think(HM)과 Qwen3-4B(CodeContests) 추가 학습

# 4. RQ1: Source — teacher가 풀이를 쓸 수 있는가

RQ1은 teacher(Thinking-ON)가 정답 풀이로 (1) 어려운 문제를 풀고, (2) student 오류 후 복구하며, (3) 그 오류를 인식하는지 테스트.

## 4.1 정답 풀이는 hard-problem solving을 크게 개선

- HM에서 12번 screening rollout에 정답이 하나도 없는 hard 문제만 선별 (1.7B 111개, 4B 44개, 8B 35개)
- teacher에게 (a) problem only, (b) shuffled reference(다른 문제의 풀이), (c) privileged solution 세 조건으로 4 rollout 생성

Hard-problem solving Avg@4 — privileged solution이 problem only 대비 크게 상승, shuffled는 거의 효과 없음

![](../images/2026-12-04/image-20261204014646529.png)

- Avg@4 (%): **1.7B 2.93 → 40.54 (+37.61), 4B 1.14 → 64.20 (+63.07), 8B 0.00 → 58.57 (+58.57)** (problem only → privileged)
  - shuffled reference는 거의 이득 없음 (1.7B 1.13 등) $\to$ 효과는 **task-matched** 정보에서 옴
- 단, blind audit 결과 confirmed improvement의 33.3%가 공급된 풀이를 거의 그대로 재현했고, self-contained(스스로 유도)로 판정된 비율은 45.7%에 그침

## 4.2 정답 풀이는 오류 후 복구(recovery)를 개선

- OT(OpenThoughts) Base trajectory를 128-token chunk로 나눠 두 judge(GPT-5.6-Sol, Claude Opus 4.8)가 최초 오류 chunk를 표시, 오류가 context에 포함된 상태에서 복구 여부 평가

Post-error recovery Avg@4 — privileged solution이 problem only 대비 +22.5~26.0pp

![](../images/2026-12-04/image-20261204015100086.png)

- Avg@4 (%): **1.7B 48.50 → 74.50 (+26.00), 4B 66.00 → 88.50 (+22.50), 8B 63.00 → 88.50 (+25.50)**
  - shuffled가 problem-only보다 **낮음** $\to$ 추가 복구 이득도 task-matched 정보에 의존

## 4.3 그러나 오류 인식(error recognition)은 여전히 제한적

- 복구된다고 teacher가 오류를 "인식"했다는 보장은 없음(그냥 다시 풀었을 수도). scale당 200개의 OT prefix pair(valid prefix vs erroneous prefix)로 명시적 인식 테스트

오류 인식 정확도 — privileged solution으로도 erroneous prefix를 13.0~25.5%만 flag, 50% baseline 미만

![](../images/2026-12-04/image-20261204015233575.png)

- privileged solution으로 erroneous prefix를 올바르게 flag하는 비율은 **13.0~25.5%**에 불과 (4B·8B에서는 problem only보다 오히려 낮음)
- pair accuracy 6.5~13.0%, problem only와의 차이 신뢰구간은 모든 scale에서 0 포함

> **RQ1 Takeaway**: 정답 풀이는 actionable하다 — hard-problem solving과 verified error 복구를 개선. 하지만 **명시적 오류 인식은 신뢰성 있게 개선하지 못함.** teacher는 어디서 틀렸는지 진단하지 않고도 correct continuation을 만들어낼 수 있음 $\to$ outcome guidance와 error-sensitive supervision 사이의 괴리.

# 5. RQ2: Encoding — token target이 유용한가

RQ2는 정답 풀이가 teacher의 token-level supervision을 바꾸는지, 그 변화가 correct trajectory를 선호하고 downstream gain과 연동되는지 테스트.

## 5.1 정답 풀이는 teacher의 target을 바꿈 (FKL 증가)

- fixed Base trajectory pair에서 $\Delta\text{FKL}_{\text{ref}} = \text{FKL}(\text{privileged}) - \text{FKL}(\text{problem only})$ 측정

ΔFKL — 정답 풀이가 12개 모든 설정에서 FKL 증가, trajectory/teacher thinking mode별

![](../images/2026-12-04/image-20261204020356244.png)

- 정답 풀이는 **12개 설정 모두에서 FKL을 증가**시킴. Thinking-ON trajectory에서의 FKL 증가가 Thinking-OFF 대비 약 1.80~1.97배
- 그러나 **가장 큰 sustained gain은 FKL 변화가 더 작은 Thinking-OFF rollout에서 나옴** $\to$ FKL 변화 크기는 성능 gain의 신뢰할 지표가 아님

## 5.2 Correctness ranking은 일관되지 않음

Exact-FKL AUROC — incorrect를 correct 위로 ranking하는 능력이 대부분 설정에서 ~0.5

![](../images/2026-12-04/image-20261204020611060.png)

- incorrect trajectory가 더 큰 divergence를 보이는지 AUROC로 측정 → 대부분 **0.5 근처**(Qwen3-4B Thinking-OFF에서만 일시적 우위)
- 즉 token target이 correct vs incorrect를 지속적으로 구분하지 못함

## 5.3 Branch selection은 1.7B에서만 개선

반복 학습의 pass@8 gain — Unsolved/Frontier 문제, Thinking-OFF/ON 모드별

![](../images/2026-12-04/image-20261204021154114.png)

- Unsolved: 12개 중 정답이 하나도 없었던 문제(\(0/12\)).
- Frontier: 12개 중 1~5개가 정답이었던 문제(\(1\)–\(5/12\))

Thinking-ON teacher + Thinking-OFF rollout에서 큰 gain — privileged/unprivileged teacher 모두

![](../images/2026-12-04/image-20261204021255640.png)

Branch selection Avg@4 — privileged selection이 1.7B에서만 신뢰성 있게 +5.70pp 개선

![](../images/2026-12-04/image-20261204021541027.png)

- 오류 직전 state에서 privileged teacher-student log-likelihood 차이로 branch 선택 → **1.7B만 +5.70pp 신뢰성 있는 이득.** 4B +0.67pp, 8B -1.17pp로 신뢰구간이 0 포함

> **RQ2 Takeaway**: 정답 풀이는 token-level target을 분명히 바꾸지만(FKL↑), 그 변화의 크기가 downstream gain을 설명하지 못하고, correctness ranking은 대부분 chance 수준이며, branch selection은 1.7B에서만 동작. **supervision을 바꾸는 것과 그 supervision을 correct reasoning에 정렬하는 것은 다르다.**

# 6. RQ3: Transmission — student가 그 target에서 배우는가

## 6.1 반복 학습은 pass@8을 올림 (단, 사정권 내에서만)

- OT **Unsolved**(0/12 correct Base) / **Frontier**(1–5/12) 문제에 약 16 epoch 반복 학습
- pass@8 상승. 가장 큰 gain은 Unsolved + Thinking-OFF에서 16 epoch 후 **25.4~47.9pp** (Thinking-ON은 11.6~13.1pp)
- 그러나 두 judge가 모두 incorrect로 확인한 0/16 문제에서는 Thinking-OFF Avg@16이 **3.2~7.2%**에 그침 → 반복 학습은 출력 분포를 correct sample 쪽으로 **sharpen**할 뿐, Thinking-ON의 성공을 Thinking-OFF로 **transfer**하지는 못함

## 6.2 Gain은 정답 풀이를 필요로 하지 않음

- teacher·rollout mode, 문제, 스케줄을 고정하고 **teacher가 풀이를 받는지만** 변화
- 16 epoch 후, problem-only teacher가 4B·8B 중 6개 비교 중 4개에서 더 큰 Thinking-OFF gain
  - problem-only teacher가 Thinking-OFF Avg@12를 **15.98~22.70pp** 올림 (privileged는 5.68~10.66pp)
- Thinking-ON student 학습에서는 problem-only teacher와 student 입력이 동일 → KL=0, no update. 즉 정답 풀이 추가가 training-set Avg@8을 2.8~7.4pp 올림(Thinking-OFF 생성 한정)

## 6.3 Purified OPSD는 late decline을 완화

Purified OPSD vs Standard OPSD — Qwen3 수학·OLMo exact-FKL·Qwen3-4B 코딩에서 Standard의 late decline을 Purified가 완화

![](../images/2026-12-04/image-20261204222938688.png)

- Standard OPSD는 Step 100에서 Base 대비 **1.92~3.57pp 하락**, Purified OPSD는 **0.74~1.86pp 상승**
- OLMo exact-FKL 비교(target 구성만 변경, FKL 고정): Purified target 58.52% > raw target 52.35% > Base 55.76% → **target 구성이 retention을 좌우**

> **RQ3 Takeaway**: 반복 OPSD는 pass@8을 올리지만, 가장 큰 gain은 정답 풀이 없이도 나고 Thinking-ON teacher + Thinking-OFF rollout 조합을 선호 → 새로운 추론 전달보다 **reasoning arbitrage**. Purified OPSD가 정확도를 더 잘 보존하므로 **target 구성이 retention의 핵심**.

# 7. RQ4: Expression — 풀이 없이 그 행동을 발현하는가

- mixed-outcome OT 문제에서 GPT-5.6-Sol이 오류 prefix에 repair instruction을 작성 → teacher가 privileged solution으로 correction 생성 → verifier-correct, self-contained한 것만 유지
- Correction25/50/100: Standard OPSD update의 25/50/100%를 correction token SFT로 대체 (Qwen3-4B·8B, correction dataset 125·102 문제)

Verified correction 학습 — error-prefix recovery(a)와 original-question restart(b) 모두에서 generation 정확도를 일관되게 개선하지 못함

![](../images/2026-12-04/image-20261204223813107.png)

- held-out correction NLL은 correction dose에 따라 **단조 감소**(student가 correction을 예측하는 법은 배움)
- 그러나 error prefix에서 생성 시작하면 세 variant 모두 Standard OPSD보다 **낮은 Avg@8**
- Correction100은 5-benchmark Avg@12를 **4B에서 7.25pp, 8B에서 2.42pp** 하락시킴 (Base 대비)

weight mixing / parameterization / token-selection 진단 — hindsight oracle은 +11.30pp지만 held-out critic은 chance 수준 AUROC 0.452

![](../images/2026-12-04/image-20261204223954845.png)

- Figure 8d: Qwen3-4B에서 hindsight oracle(student vs target의 선호 token을 정답 보고 고름)은 135 branch에서 **+11.30pp** 추정 → 유용한 local alternative는 존재. 그러나 held-out critic은 pooled AUROC **0.452**로 chance 수준 → 사전에 고를 수 없음

> **RQ4 Takeaway**: verified correction 학습은 correction NLL은 낮추지만 generation 중 error recovery를 신뢰성 있게 개선하지 못하고 broader accuracy를 해칠 수 있음. **correction을 더 잘 예측한다 $\ne$ 생성 중 그 repair를 적용한다.**

# 8. Experiments 종합

- **Teacher 성공 $\ne$ student gain**: matched problem-only/privileged Standard OPSD run의 weight를 섞어보면, Step 100에서 privileged endpoint는 Thinking-OFF에서 problem-only weight보다 낮고 Thinking-ON에서 약간 낮음 → privileged endpoint는 정확도 우위 없음
- **가장 큰 gain은 reasoning arbitrage와 일치**: problem-only teacher가 privileged teacher를 자주 따라잡거나 능가. 16 epoch 후 verified Unsolved 문제의 Thinking-OFF Avg@16은 3.2~7.2%(Thinking-ON은 61.7~78.2%)로, Thinking-ON의 성공이 Thinking-OFF interface로 넘어오지 않음
- **late decline은 기본 설정을 넘어 지속**: Standard OPSD는 full-parameter 학습, unclipped FKL, 긴 rollout에서도 Base 아래로 끝남
- **selection·correction은 별도 평가 필요**: hindsight oracle은 이득이 크지만(+11.30pp) held-out critic은 chance(AUROC 0.452). target availability, selection, retention, generation을 각각 분리 평가해야 함

# 9. Conclusion & Limitations

- **결론**: 세 Qwen3 scale에서 OPSD의 worked solution이 supervision과 student 행동에 미치는 영향을 감사한 결과, 정답 풀이는 teacher의 solving·recovery를 개선하지만 **오류 인식이나 correctness-sensitive token supervision은 신뢰성 있게 개선하지 못함.** 가장 큰 gain은 4B·8B에서 problem-only teacher로 재현되며 teacher의 thinking mode를 따라감(reasoning arbitrage). **정확도 gain만으로 privileged solution의 추론 전달을 입증할 수 없고**, 병목은 Source 이후 Encoding·Transmission·Expression 전반에 걸쳐 있음
- **Limitations (저자 언급)**:
  - correction pilot(RQ4)은 held-out 25·20문제의 small, near-ceiling 설정 (Frozen-Base 정확도 이미 86~92%)
  - 0/16 Unsolved 실험의 16 epoch는 small set에서 약 30·12·6 optimizer update에 불과 → "transfer 없음"은 이 적은 update 범위 내 관찰
  - correctness ranking(AUROC)·branch selection은 coarse diagnostic이며 gradient 강도나 update 유용성을 직접 측정하지 않음
  - thinking-mode 메커니즘(왜 Thinking-ON→Thinking-OFF가 효과적인지)은 미해결 (Kim & Lee 2026의 compression 가설 제시에 그침)
- **향후 평가 지침**: teacher가 풀이를 받는지만 다른 run을 비교하고, Base·trained student를 두 thinking mode에서 모두 평가하며, availability/selection/retention/generation을 분리 측정할 것

# Takeaways

- OPSD의 "privileged solution"은 teacher가 **문제를 풀고 오류 뒤 복구하는 데는 쓰이지만**, 오류를 진단하거나 correct trajectory를 선호하는 token target을 만드는 데는 쓰이지 못함
- student 성능 향상의 상당 부분은 정답 풀이가 아니라 **Thinking-ON teacher로 Thinking-OFF 생성을 지도하는 reasoning arbitrage**에서 옴 — problem-only teacher가 Thinking-OFF Avg@12를 더 많이(15.98~22.70pp vs 5.68~10.66pp) 올림
- 반복 학습은 분포를 sharpen할 뿐 Thinking-ON의 성공을 Thinking-OFF로 transfer하지 못하고(0/16 문제 Avg@16 3.2~7.2%), verified correction 학습은 NLL은 낮추되 generation 복구를 개선하지 못함
- 실무 시사점: distillation에서 **정확도 상승 = 특정 신호(정답 풀이) 전달**이라는 가정은 위험. ablation으로 "그 신호가 동일 학습 대비 무엇을 더하는지"를 반드시 통제해야 함. Purified OPSD처럼 **target 구성**이 retention에 더 큰 영향을 줄 수 있음
