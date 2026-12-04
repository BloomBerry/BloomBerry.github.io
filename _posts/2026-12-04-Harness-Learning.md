---
title: "[Agent] Harness Learning: execution feedback로 harness 코드를 고치는 proposer를 RL로 학습해 test-time adaptation"
---



# [Agent] Harness Learning: execution feedback로 harness 코드를 고치는 proposer를 RL로 학습해 test-time adaptation

- paper: https://arxiv.org/pdf/2609.35738
- arXiv preprint (인용수: 4회, '26-12-04 기준)
- 저자: Alvin Zhang, Xuecheng Liu, Zixuan Wang, Fahim Tajwar, Daman Arora, Ruslan Salakhutdinov, Daniel Khashabi, Yuda Song, Andrea Zanette (Johns Hopkins University / Carnegie Mellon University)
- downstream task: LLM agent harness 자동 개선 — Reasoning Gym (21개 unseen task family), Multi-hop QA (HotpotQA $\to$ MuSiQue, 2WikiMultihopQA)
- 주요 용어
  - **Harness**: foundation model 호출, tool 사용, 정보 흐름을 조직하는 실행 가능한 프로그램(`harness.py`). 모델이 무엇을 보고, 어떤 tool을 쓰고, 실행이 어떻게 진행되는지를 결정. solver 파라미터를 바꾸지 않고 harness만 바꿀 수 있음
  - **Proposer / Solver**: Proposer $\pi_\theta$는 harness를 수정하는 revision policy(학습 대상), Solver는 harness 안에서 호출되는 frozen LLM. test time에는 둘 다 frozen
  - **Harness learning**: executable program 위의 **meta-learning**. outer loop = proposer 학습, inner loop = proposer가 execution feedback으로 harness를 반복 수정. harness revision이 gradient-based adaptation의 weight update 역할
  - **Execution report**: harness를 feedback 질문 $Q^{\text{fb}}$에 실행해 얻은 점수, outcome, 실패 trace 요약. proposer 입력 $x_t = $ (task description, $h_{t-1}$, report)
  - **Single-step RL / Multistep RL**: seed harness 기반 독립 revision context로 학습 vs. 선택된 중간 harness(successive revision state)를 context로 추가해 학습. 둘 다 reward는 해당 revision의 immediate 성능

# 1. Motivation

- Agent 성능은 모델뿐 아니라 **harness**(context 구성, tool 호출, control flow)에 크게 좌우됨 (SWE-agent, Reflexion 등)
  - harness 적응은 모델 파라미터를 안 건드리고 모델 활용 방식을 개선하는 수단
- 하지만 좋은 harness revision을 찾으려면 test time에 **반복적 시행착오**가 필요하고, 한 task에서 효과 있던 revision이 다른 task로 transfer되지 않음
- 기존 harness optimization(DSPy, AFlow, Meta-Harness, AutoHarness 등)은 대부분 task별 search/프롬프팅에 의존

  $\to$ **"execution feedback으로 harness를 고치는 능력 자체를 학습해서, 학습 때 못 본 task에 일반화시킬 수 있는가?"**

Harness learning 개요: proposer가 task/harness/execution report를 읽고 code edit $y_t$ 생성 $\to$ 수정 harness 실행 $\to$ reward 및 다음 round feedback

![](../images/2026-12-04/image-20261204103358107.png)

# 2. Contribution

1. **Learning to adapt executable harnesses at test time**: harness revision을 executable program 위의 meta-learning으로 정식화. proposer는 execution outcome으로부터 revision rule을 학습하고, test time에는 **파라미터 업데이트 없이** feedback만으로 새 task의 harness를 적응
2. **Generalization to unseen tasks**: SFT/RL 어디에도 쓰지 않은 Reasoning Gym 21개 family, 그리고 HotpotQA로만 학습한 proposer가 MuSiQue·2WikiMultihopQA로 transfer
3. **Iterative test-time adaptation**: individual revision으로만 학습한 proposer도 여러 round에 걸쳐 harness를 계속 개선. 학습이 revision 신뢰성, harness 구조, 생성 tool 사용을 어떻게 바꾸는지 분석

# 3. Related Works

- **Harness optimization**: DSPy, AFlow, Meta-Harness, AutoHarness. 동시기 학습 기반 연구 — **Harness-R1**(teacher SFT + GRPO, frozen target agent), **JIT-Agent**(task-conditioned harness 생성/수정/진화, Evo-GDPO), **Ornith**(scaffold 생성과 task solving joint RL)
  - 본 논문 차별점: solver 고정, **task family 단위로 unseen transfer** 평가, **successive revision** 연구
- **Meta-learning**: MAML, RL$^2$, AdaptFlow(workflow initialization 학습), The Last Harness(harness-evolution blueprint outer loop). 본 논문은 harness code 자체를 adapted object로, proposer를 adaptation rule로 둠
- **Self-improvement**: Self-Refine, Reflexion, STOP, Darwin Gödel Machine, TTHE(unlabeled trace로 harness 적응), SEAL

Harness-R1 / JIT-Agent / Ornith / Harness Learning 학습 신호·적응 방식 비교

![](../images/2026-12-04/image-20261204104429881.png)

# 4. Harness Learning as Meta-Learning

## 4.1 Tasks, harnesses, execution feedback

- **Task** = description + 질문 집합 + $[0,1]$ grader. Reasoning Gym family(`maze`, `sudoku` 등) 또는 QA benchmark 하나가 하나의 task
- **Harness quality**: 질문 집합 $Q$에 대한 평균 점수

$$J(h;Q)=\frac{1}{|Q|}\sum_{q\in Q}\text{score}(h,q)$$

- **Question set 분리**: $Q^{\text{fb}}$(report 생성), $Q^{\text{score}}$(candidate 채점), $Q^{\text{eval}}$(held-out 평가). eval은 adaptation에 쓰는 질문과 항상 disjoint

## 4.2 Harness adaptation (inner loop)

- seed harness $h_0$에서 $T$ round 진행. round $t$에서:

$$
\begin{aligned}
r_t &= \operatorname{Report}\!\left(h_{t-1}, Q_t^{\text{fb}}\right), \\
x_t &= \left(\text{task description},\,h_{t-1},\,r_t\right), \\
y_i &\sim \pi_\theta(\cdot \mid x_t), \\
h'_i &= \operatorname{Apply}(h_{t-1},y_i), \\
h_t &= \operatorname{Select}\!\left(h_{t-1},\{h'_i\}_{i=1}^{G};Q_t^{\text{score}}\right).
\end{aligned}
$$

- **Apply**: 응답에서 SEARCH/REPLACE 형태 code edit을 추출해 parent에 적용 (parse/apply 실패 시 invalid)
- **Select** (protocol별 상이)
  - Reasoning Gym: $G=1$, dev score가 현재 harness보다 **좋아질 때만** 채택
  - QA: $G=8$, 실패 candidate는 0점, parent보다 낮아도 **최고점 candidate로 전진**
- **Outer loop 목표**: $\max_\theta \mathbb{E}[J(h_T;Q^{\text{eval}})]$ — 실제 학습은 개별 revision의 immediate 성능을 surrogate로 사용 (greedy)

## 4.3 Training the proposer

- **(Optional) SFT init**: teacher가 seed harness + report를 보고 낸 revision 중 seed보다 개선되고 quality filter를 통과한 것만 SFT
- **RL from revision outcomes** (GRPO): 같은 scoring set에서 $G$개 candidate 평가

$$r_i = J(h'_i;Q^{\text{score}}) + v_i$$

  - $J(h_i^′;Q^{score})$: 후보 harness \($h_i^′$)를 scoring 질문 집합 $Q^{score}$에서 실행했을 때의 평균 grader 점수
  - $v_i$: edit validity/실행 성공 auxiliary reward. 
    - Reasoning Gym: $$v_i=0.05\,\mathbf{1}[y_i\text{ parses}]+0.10\,\mathbf{1}[h'_i\neq\bot]+0.15\,\rho_{\text{run}}(h'_i)$$  ($\rho_{\text{run}}$: 완료된 scoring trial 비율. 모두 실행되지만 전부 오답인 harness는 0.30)
  - QA: $r_i=J(h'_i;Q^{\text{score}})+0.1$ (valid일 때), invalid면 0
  
- **Training on successive revision states**: 선택된 candidate harness와 갱신된 report로 추가 context 구성 $\to$ Multistep RL. Reasoning Gym은 offline phase 사이에 state refresh, QA는 online 생성

RL for harness revision: $G$개 edit $\to$ frozen solver로 평가 $\to$ group-normalized advantage $\to$ GRPO update, multistep은 선택 harness를 다음 input으로

![](../images/2026-12-04/image-20261204110950132.png)

# 5. Experimental Setup

Reasoning Gym vs Multi-hop QA 실험 설정 요약

![](../images/2026-12-04/image-20261204111133456.png)

- **Seed harness**: Reasoning Gym은 solver 1회 호출 후 답 추출하는 최소 harness. QA는 two-hop retrieve-and-summarize (BM25 over 5.23M Wikipedia abstracts)
- **Canonical vs format-varied**: 표준 형식 질문 vs 동일 task를 다른 형식으로 제시
- Reasoning Gym family당 dev 25 / held-out 75 instance(questions)
- SFT corpus: 432 examples (teacher 8 proposal 중 $J(h';Q^{\text{dev}})\ge\max\{J(h_0)+0.08, 0.40\}$ + 필터 통과), 그중 48%(207개)가 interpreter loop. LoRA r=32, ~2.9 epoch
- Single-step RL: 640 contexts, $G=8$, lr $10^{-6}$, 16 updates 중 update 10 checkpoint 보고, KL 없음

Reasoning Gym 평가 설정: dev 25 / held-out 75 / 8 proposals / 5 rounds 등

![](../images/2026-12-04/image-20261204132056863.png)

SFT·RL에 사용한 Reasoning Gym task family 목록

![](../images/2026-12-04/image-20261204132205915.png)

SFT 데이터 수집 및 학습 설정

![](../images/2026-12-04/image-20261204132351873.png)

Single-step RL context pool: family × parent harness

![](../images/2026-12-04/image-20261204132659364.png)

Single-step RL 하이퍼파라미터 및 solver 실행 설정

![](../images/2026-12-04/image-20261204133155311.png)

Multistep RL offline 2-phase 학습 절차

![](../images/2026-12-04/image-20261204133344989.png)

# 6. Experiments

## 6.1 Reasoning Gym: transferable revision 학습

Single-step revision: seen 3 / unseen 3 family 및 21 OOD family 평균, teacher·seed·best-of-8 표시

![](../images/2026-12-04/image-20261204142032735.png)

- **Generalization of individual revisions**: 21 unseen family 평균 single-revision score **0.32 (Base) $\to$ 0.49 (SFT) $\to$ 0.62 (RL)**
  - 전체 proposal 평균 기준이라 best candidate 선택에 의존하지 않음
  - RL 후 평균 proposal이 **seed harness를 넘어섬** (Base, SFT는 seed 아래)
- **Teacher 대비**: 4B proposer가 35B teacher를 평균에서 상회 (**0.62 vs 0.56**), 단 oracle best-of-8에서는 teacher가 더 높음 (0.83 vs 0.85)
  
  $\to$ SFT 초기화 후 execution outcome으로 학습하면 teacher보다 **평균 proposal 품질**을 끌어올릴 수 있음

| (21 OOD families, mean / best-of-8) | Tool loop | Base | SFT | Single-step RL | Teacher (35B) |
|---|---|---|---|---|---|
| Held-out score | 0.69 | 0.32 / 0.63 | 0.49 / 0.78 | **0.62** / 0.83 | 0.56 / 0.85 |

Single-step revision task family별 mean / best-of-8 전체 결과

![](../images/2026-12-04/image-20261204142332926.png)

- 어려운 5개 family(knight_swap, letter_jumble, modulo_grid, sokoban, ab; †)는 메인 비교에서 제외. 26개 전체 평균: Base 0.282, SFT 0.415, Single-step RL 0.528, Teacher 0.501
- **Gains across rounds**: format-varied에서 Single-step RL은 5-round gain 대부분을 **첫 revision**에서 얻고, SFT는 점진적으로 개선. canonical에선 둘이 비슷한 schedule
- **Sequential vs independent**: 순차 5 proposal로 retained harness가 독립 8 proposal의 oracle best-of-8에 근접하거나 초과 $\to$ 작은 proposal budget을 효율적으로 사용

Multistep revision on unseen families: canonical / format-varied round별 곡선, proposal budget 비교

![](../images/2026-12-04/image-20261204142753398.png)

- 확장 24-family 세트에서 5 round 후 held-out (Table 13): 5 revision 후 held-out 성능, 24 family 평균

![](../images/2026-12-04/image-20261204143320532.png)

question format × training exposure별 revision round 곡선

![](../images/2026-12-04/image-20261204150231364.png)

## 6.2 Multi-hop QA: unseen QA benchmark에서 retrieval workflow 적응

HotpotQA/MuSiQue/2Wiki 10-round EM 곡선 및 independent vs sequential 비교

![](../images/2026-12-04/image-20261204150347432.png)

- **Progress over rounds**: 두 RL proposer 모두 첫 revision 이후에도 계속 개선, 세 benchmark(unseen 2개 포함)에서 Base보다 높게 끝남
  - Base는 HotpotQA, MuSiQue에서 오히려 **seed보다 낮게** 끝남
  - 첫 revision이 10-round gain의 1/3~2/3만 차지 $\to$ Reasoning Gym보다 더 오래 개선 지속
- **Sequential vs independent** (Table 23): MuSiQue에서 Single-step RL 독립 revision 평균 **0.15 EM**(seed 0.14와 거의 동일) vs 10 round 후 **0.27**
  - unseen 두 benchmark 모두에서 RL proposer의 평균 최종 run이 **독립 80 proposal의 oracle best**보다도 높음
  - 단, proposal 수만 맞췄고 총 compute·feedback은 unmatched

Independent single-step QA revision, 80 proposal 통계

![](../images/2026-12-04/image-20261204150807677.png)

## 6.3 Revision sequence 학습의 효과

- successive revision context로 학습(Multistep RL)해도 **individual revision 학습 대비 일관된 개선 없음**
  - Reasoning Gym: canonical에선 Multistep > Single-step, format-varied에선 반대. 고정된 later-round state 학습도 gain 없음 (round-5 dev 0.615 vs Single-step 0.660, paired diff $-0.045\pm0.048$)
  - QA: 두 설정의 최종 점수 거의 동일
- $\to$ **single-revision 학습만으로도 iterative improvement가 emergent하게 나타남**

# 7. Analysis

## 7.1 학습이 proposal 신뢰성을 높임

proposal reliability 및 harness structure: Reasoning Gym / QA

![](../images/2026-12-04/image-20261204150949573.png)

- failed edit + zero-scoring harness 비율 (Table 10): 평가 세트별 proposal validity: failed edit / zero-scoring

  ![](../images/2026-12-04/image-20261204152010092.png)

- unseen family에선 감소분 대부분이 **RL에서** 나옴 (SFT만으론 거의 그대로). QA에서도 RL로 유사한 감소 $\to$ 매 round 선택 가능한 viable candidate가 많아져 반복 개선 유지에 기여

failed edit 처리 방식에 따른 sensitivity — 세 규칙 모두 RL > teacher

![](../images/2026-12-04/image-20261204152128539.png)

## 7.2 학습된 harness의 정성 분석

- **Reasoning Gym**: SFT·RL 모두 주로 **interpreter loop** 생성 — solver가 계산을 code로 작성하고 runtime에 실행 위임 (unseen 5 family에서 SFT 77%, RL 78%)
  - helper-tool composition directive를 주면 helper가 답에 기여하는 harness는 소수. composition reward도 일관된 이득 없음
  - 실패한 composed harness는 올바른 helper 알고리즘(maze BFS, sudoku backtracking, primality sieve)을 갖고도 **question parsing / tool communication / answer extraction** 실패
- **QA**: RL은 multi-hop retrieval을 유지, Base는 종종 single solver call로 축소하거나 solver를 제거
  - 흔한 RL revision: summary로 다음 retrieval을 유도하되 **retrieved passage를 answering call에 직접 전달** (query 생성용 evidence와 답변용 evidence 분리)
  - 그 외: third retrieval hop 추가, draft answer가 passage에 없으면 재검색하는 verification branch

학습된 QA revision: answering call이 retrieved passage를 직접 읽음

![](../images/2026-12-04/image-20261204152853515.png)

Seed QA harness와 RL harness의 대표적 edit 3종: evidence rewiring / third hop / verification branch

![](../images/2026-12-04/image-20261204153108398.png)

prompt·학습 설정별 harness composition audit

![](../images/2026-12-04/image-20261204153748625.png)

composed harness에서 관찰된 실패 유형

![](../images/2026-12-04/image-20261204153936766.png)

## 7.3 Repeated revision

- QA gain이 더 오래 누적되는 이유로 **seed harness 차이** 가설: Reasoning Gym은 single-step에서 바로 interpreter loop가 도입되어 이후 여지가 적음, QA seed는 retrieval depth·evidence access·search trigger를 후속 round에서 계속 정제 가능
  - 단 학습/선택 protocol도 달라 seed만의 효과로 단정 불가
- QA Single-step RL은 seed-harness input으로만 학습했는데도 intermediate harness와 report에서 계속 개선 $\to$ 학습 분포 밖 adaptation context로도 일반화
- 남은 질문: round 간 credit assignment를 하는 학습이 긴 revision chain을 더 효과적으로 만들까?

# 8. Conclusion & Limitations

- **Conclusion**: 학습은 proposer만, test time엔 proposer·solver 모두 frozen. Reasoning Gym 21 unseen family에서 single-step score 0.32 $\to$ 0.62로, 4B proposer가 35B teacher를 평균에서 앞섬. HotpotQA로 RL한 proposer가 unseen QA benchmark로 transfer. individual revision으로 학습한 policy도 multi-round 개선 가능
- **Limitations (저자 명시)**
  - 고정된 revision prompt와 고정 solver, Reasoning Gym supervision은 **단일 35B teacher**(첫 round revision만, interpreter loop에 편중) $\to$ SFT가 학습하는 revision 전략 범위 제한
  - proposer가 스스로 code inspection·테스트 실행을 선택하지 못함 (externally generated report만 사용) $\to$ tool-using agentic proposer 학습이 future work
  - solver 고정 $\to$ harness 생성 학습과 harness 활용 학습의 상호 강화는 미검증 (Ornith식 joint training)
  - successive/independent 비교는 feedback·parent·selection이 함께 달라져 feedback 기여를 분리하지 못함. QA 비교는 proposal 수만 맞추고 compute는 unmatched
  - Reasoning Gym 메인 비교에서 어려운 5 family 제외

## Takeaways

- harness를 "weight 대신 업데이트되는 대상"으로 보고, **revision 능력 자체를 RL로 학습**하는 meta-learning 프레이밍이 깔끔함
- 작은 4B proposer가 execution reward RL만으로 35B teacher의 평균 revision 품질을 넘음 — 특히 **RL이 invalid/zero-score proposal을 크게 줄이는 것**이 핵심 이득
- **Single-step 학습만으로 multi-round 개선이 emergent**, multistep 학습의 추가 이득은 불분명 — round 간 credit assignment는 열린 문제
- 학습된 harness는 주로 interpreter loop(Reasoning Gym)나 evidence routing 수정(QA)으로 수렴 — helper-tool composition은 interface 실패로 잘 안 됨
- 실무적으로: harness 자동 개선 agent를 만들 때 **validity reward + held-out selection + 반복 revision** 조합이 유효한 레시피
