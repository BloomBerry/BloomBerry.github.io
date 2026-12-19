---
title: "[LLM] Privileged Information Distillation: CoT 없이 action만으로 frontier agent를 distill하기"
---



# [LLM] Privileged Information Distillation for Language Models

- paper: https://arxiv.org/pdf/2602.04942
- ICML 2026 (인용수: 138 회, '26-12-17 기준)
- 저자: Emiliano Penaloza, Dheeraj Vattikonda, Nicolas Gontier, Alexandre Lacoste, Laurent Charlin, Massimo Caccia (ServiceNow, Mila Quebec, Université de Montréal, McGill, HEC Montréal)
- downstream task: Multi-turn agentic tool-calling (τ-Bench, Travel Planner, GEM) 환경에서 frontier agent distillation
- 주요 용어
  - **Privileged Information (PI)**: 학습 시점에만 주어지고 inference 시점에는 사라지는 정보. ex. frontier model의 성공 trajectory. 이를 조건으로 주면 모델이 혼자서는 못 푸는 태스크를 풀 수 있게 됨
  - **action-only PI**: frontier model이 내부 CoT($\mathbf{z}$)는 숨기고 action($\mathbf{a}$) trajectory만 노출하는 상황. 표준 distillation은 reasoning을 베끼는데 그게 불가능해짐
  - **$\pi$-Distill**: PI-conditioned teacher $\pi_\theta^T(\mathbf{o}\mid s,\mathbf{I})$와 unconditioned student $\pi_\theta^S(\mathbf{o}\mid s)$가 **파라미터를 공유**하며 동시에 학습되는 joint objective
  - **OPSD (On-Policy Self-Distillation)**: student를 sampling policy로 삼아 on-policy RL을 돌리되, student와 PI-conditioned teacher 사이 reverse KL penalty를 dense reward처럼 쓰는 방식
  - **distributional shift**: PI를 조건으로 주면 sampling 분포가 unconditioned policy에서 크게 벗어남. teacher→student 전이를 어렵게 만드는 핵심 요인 ($D_{\text{KL}}(\pi^T \| \pi^S)$로 측정)

# 1. Motivation

- **Train-time PI는 강력하지만 전이가 어렵다.** PI를 조건으로 주면 LM이 혼자서는 실패할 태스크도 성공시킬 수 있어 hard, long-horizon RL에 유용함. 하지만 inference 시점엔 PI가 없으므로, PI로 학습한 능력을 PI 없이 행동하는 policy로 **transfer**하는 것이 근본 문제임.

- **Frontier model distillation에서 표준 파이프라인이 깨진다.** 업계 표준은 frontier 출력에 SFT 후 RL인데, 대부분의 provider(ex. OpenAI)가 full Chain-of-Thought(CoT)를 가리고 action summary만 노출함. 성공한 행동은 관찰 가능하지만 **그 행동을 하게 된 reasoning은 관찰 불가** → 표준 distillation 불가.

- **두 가지 어려움이 겹친다.**
  1. non-frontier 모델은 PI를 자동으로 활용하지 못함 → PI를 쓰는 법을 **명시적으로 배워야** 함 (section 7 참조)
  2. PI 조건부 policy는 sampling 분포가 크게 shift → transfer가 불안정

- naive한 해법(PI-conditioned policy를 먼저 학습 후 unconditioned로 distill)은 off-policy라 불안정하고, 두 policy를 따로 학습해 비효율적이며 suboptimal함 (figure 11).

# 2. Contribution

1. **PI를 위한 알고리즘**: $\pi$-Distill과 OPSD, 두 가지 train-time PI 학습법 제안
2. **CoT 없이 distill**: action alone으로 frontier model을 효과적으로 distill. 특히 $\pi$-Distill이 full CoT를 쓰는 SFT+RL baseline을 일관되게 능가
3. **Generalization**: τ-Bench, Travel Planner에서 baseline 대비 큰 향상 + GEM의 8개 OOD tool-use 태스크로 강한 일반화

# 3. Background

- **Agentic MDP**: policy $\pi_\theta(\cdot\mid s)$가 context $s$(user prompt + 과거 출력 + 환경 응답)와 상호작용. output $\mathbf{o}=(\mathbf{z},\mathbf{a})$는 reasoning token $\mathbf{z}$와 action token $\mathbf{a}$로 구성.
- **RL + GRPO**: $J(\pi_\theta)=\mathbb{E}[R(\mathbf{o},s)]$를 GRPO로 최적화. token-level importance ratio와 group-relative advantage 사용. 원 GRPO의 base model KL penalty는 성능을 해친다는 최근 연구에 따라 **제거**.

$$J_{\text{GRPO}}(\theta)=\mathbb{E}\left[\frac{1}{\sum_g K_g}\sum_{g,k}\min\left(\rho_{g,k}A_{s,g},\,\text{clip}(\rho_{g,k},1-\epsilon,1+\epsilon)A_{s,g}\right)\right]$$

$\pi$-Distill 프레임워크 개요: teacher trajectory 수집 → PI로 변환 → shared-param teacher/student joint 학습

![](../images/2026-12-16/image-20261219101956354.png)

# 4. π-Distill (Privileged Information Distillation)

**핵심 아이디어**: 단일 shared-parameter 모델 $\theta$가 teacher $\pi_\theta^T(\mathbf{o}\mid s,\mathbf{I})$(PI 조건부)와 student $\pi_\theta^S(\mathbf{o}\mid s)$(PI 없음)를 동시에 수행. 두 objective를 함께 최적화.

- **Teacher objective** (식 2): teacher를 reward 최대화 방향으로 업데이트하되, student 쪽으로 reverse KL penalty를 걸어 proximity 유지. student를 stop-gradient.

$$J_{\text{Teacher}}(\theta)=\mathbb{E}_{\mathbf{o}\sim\pi_\theta^T}\left[R(\mathbf{o},s)\right]-\beta D_{\text{KL}}\left(\pi_\theta^T(\mathbf{o}\mid s,\mathbf{I})\,\|\,\text{sg}(\pi_\theta^S(\mathbf{o}\mid s))\right)$$

  - 목적 (i) teacher가 student에게 친숙한 high-reward mode로 fit → 전이 용이, (ii) shared param을 통해 teacher 지식이 student로 전파

- **Student objective** (식 3): teacher(PI 접근)가 sampling, 하지만 student(PI 없음)를 업데이트. importance ratio $\pi^S/\text{sg}(\pi^T)$로 off-policy 보정. teacher의 high-reward 행동을 PI 없이 재현하도록 학습.

  ![](../images/2026-12-16/image-20261219113321980.png)

- **최종 objective** (식 4):

$$J_{\pi\text{-Distill}}(\theta)=\alpha J_{\text{Teacher}}(\theta)+(1-\alpha)J_{\text{Student}}(\theta),\quad \alpha\in[0,1]$$

  - $\alpha=1$: teacher 중심(student는 shared param으로 간접 개선), $\alpha=0$: student가 teacher의 현재 행동에서 학습, $\alpha=0.5$: 둘 다 joint 최적화

- **Variational EM 관점**: E-step이 teacher $\pi^T$를 개선하고 M-step이 student $\pi^S$로 distill하는 approximate Variational EM으로 해석 가능. 기존 연구(Zhou et al., 2025)와 달리 **ground-truth 정답을 가정하지 않고** teacher/student가 param을 공유.

$\pi$-Distill 전체 학습 절차

![](../images/2026-12-16/image-20261219114131339.png)

# 5. OPSD (On-Policy Self-Distillation)

- $\pi$-Distill이 off-policy(teacher가 sampling)인 데 반해, OPSD는 **student가 sampling**하는 on-policy 방식. student와 PI-conditioned teacher 사이 reverse KL을 per-token dense reward로 사용.

$$J_{\text{OPSD}}(\theta)=\mathbb{E}_{\mathbf{o}\sim\pi_\theta^S}\left[R(\mathbf{o},s)\right]-\beta D_{\text{KL}}\left(\pi_\theta^S(\mathbf{o}\mid s)\,\|\,\text{sg}(\pi_\theta^T(\mathbf{o}\mid s,\mathbf{I}))\right)$$

- ground truth 없이 PI transfer를 다루고, 여러 PI type에 대해 언제 실패하는지 특성화. (동시기 연구들이 ground-truth answer, reflective self-feedback, continual learning 설정에서 유사 objective를 제안)

OPSD 전체 학습 절차

![](../images/2026-12-16/image-20261219154310591.png)

# 6. Experimental Setting

## 6.1 Benchmarks & PI sources

- **벤치마크**: τ-Bench(retail 115 + airline 50 held-out, airline은 OOD), Travel Planner(train 45, held-out 180), GEM QA multi-turn tool-use(7개 환경, OOD). 비용 절감 위해 τ-Bench user simulator는 Qwen-14B로 교체, reward hacking 유발하던 `transfer_to_human_agents` tool 제거.
- **PI 출처**: `DeepSeek-chat-v3.1`(open-source라 reasoning token 접근 가능)에서 trajectory mining. CoT 접근을 가정하는 baseline은 soft upper bound 역할.
- **PI 3종** (figure 3):
  1. **Tool calls & arguments**: 함수명 + 입력 인자 전체 (가장 정보 풍부)
  2. **Tool calls only**: 함수명만, 인자는 모델이 추론
  3. **Self-generated hints**: 학습된 모델이 성공 trajectory를 요약한 hint (가장 압축적)
- 수집: τ-Bench retail 15,885 traces, Travel Planner 1,986 traces. 태스크당 step 최소 trajectory 선택 → Travel Planner 45/45, τ-Bench 300/500 태스크에 PI 확보.

frontier trace를 3종 PI로 변환하는 방식

![](../images/2026-12-16/image-20261219161800905.png)

## 6.2 Models & Baselines

- **모델**: Qwen3-4B, Qwen3-8B, R1-Distill-Llama-8B. (R1-Distill-Llama-8B는 PI 조건부로도 correct trajectory 생성 실패 → RL 불가라서 SFT w/ CoT로만 warm-start)
- **Baselines**: standard RL, SFT(with/without CoT), SFT→RL. $\pi$-Distill은 $\alpha\in\{0,0.5,1\}$, OPSD. SFT+RL baseline은 여러 SFT checkpoint를 sweep 후 best 보고.

# 7. Main Results

Travel Planner / τ-Bench Retail / τ-Bench Airline OOD 전체 결과, shaded row가 제안 기법

![](../images/2026-12-16/image-20261219161954111.png)

- **$\pi$-Distill이 full CoT baseline을 능가.** DeepSeek V3.1 Chat-671B base가 upper bound (45.0 / 51.3 / 40.0).
  - **Qwen3-8B**: $\pi$-Distill($\alpha=1$)이 Travel Planner **44.1%** vs SFT w/ CoT + RL 32.3% ($\to$ +11.8pp). τ-Bench Retail은 $\alpha=0$에서 **31.1%** vs 29.1% ($\to$ +2.0pp), Airline(OOD)은 $\alpha=0$에서 **12.0%** vs 8.0% ($\to$ +4.0pp).
  - **Qwen3-4B**: $\pi$-Distill($\alpha=0.5$) Travel Planner **33.8%** vs SFT w/ CoT + RL 26.4%. τ-Bench Retail은 $\alpha=0$에서 **25.3%** vs 23.3%.
  - best-case 향상: Travel Planner **+11.8%**, τ-Bench retail **+2.08%**, airline **+6.00%** (vs SFT w/ CoT + RL).
- **효율성**: SFT+RL은 여러 checkpoint sweep 필요한데 $\pi$-Distill은 **단일 학습 phase**로 더 좋은 성능. 이미 SFT를 거친 R1-Distill-Llama-8B에도 여전히 유효.
- **best $\alpha$는 설정마다 다름** (section 8에서 분석).
- **OPSD**: τ-Bench에서 base RL과 SFT w/o CoT + RL을 크게 상회, Travel Planner에선 유사. model capacity와 함께 scaling (Qwen3-4B 2위, Qwen3-8B 1위).

Qwen3-8B의 Travel Planner / τ-Bench retail bar chart: $\pi$-Distill·OPSD가 모든 baseline 상회

![](../images/2026-12-16/image-20261219163830369.png)

# 8. Out-of-Domain & 무엇이 PI 학습을 결정하는가

## 8.1 OOD (GEM 7개 search-tool 환경)

- τ-Bench retail best checkpoint로 GEM suite에서 Pass@1 / Pass@10 평가 (figure 4).
- 두 Qwen3 모두 $\pi$-Distill 변형이 base와 standard RL을 일관 상회. Qwen3-8B에선 $\alpha=0,0.5$가 SFT w/ CoT + RL도 유의하게 능가.
- **standard RL은 모든 벤치에서 base보다 열화**. 반면 $\pi$-Distill/OPSD는 forgetting이 훨씬 적음.
- 스케일 효과: 강한 reasoner일수록 on-policy(self-generated CoT) 쪽 이득 → Qwen3-8B에서 OPSD가 significant 향상, Qwen3-4B에선 OPSD가 열화(작은 모델은 teacher supervision에 overfit 가능성).

## 8.2 What matters (section 7)

- 두 핵심 driver: (i) conditioned/unconditioned 간 **KL divergence** $D_{\text{KL}}(\pi^T_{\text{base}}\|\pi^S_{\text{base}})$, (ii) PI의 **utility** $\Delta=\text{score}(\pi^{PI})-\text{score}(\pi^{RL})$.
- **$\pi$-Distill** (figure 5):
  - 초기 KL이 클수록 final 성능 하락 경향
  - **$\alpha=1$ (teacher only)**: teacher가 PI를 쓰는 법을 배우면 이득($\Delta<0$여도 train 후 $\Delta_{\max}>0$). 단 teacher-student collapse($\pi^T\approx\pi^S$) 주의 (figure 7: $\beta=0$이면 early collapse)
  - **$\alpha=0$ (student only)**: 낮은 KL + 양의 utility가 성공 예측 변수. KL 커지면 성능 하락
  - **$\alpha=0.5$ (joint)**: 16개 중 7개에서 best, worst는 단 1회 → **가장 robust**, 독립 학습의 failure mode 완화
- **OPSD** (figure 8): $\pi$-Distill과 달리 높은 KL이 반드시 나쁘지 않음. **PI의 정보량(information content)이 가장 강한 성공 예측 변수** — Tool Calls & Arguments(가장 풍부)가 전반적으로 best.

$\pi$-Distill: PI type × $\alpha$별 held-out 성능과 utility $\Delta$

![](../images/2026-12-16/image-20261219164548004.png)PI type × 알고리즘별 peak 향상 $\Delta_{\max}$

![](../images/2026-12-16/image-20261219165039050.png)

OPSD: 정보량이 KL보다 중요함을 보이는 분석

![](../images/2026-12-16/image-20261219165211331.png)

## 8.3 $\beta$ ablation

- student-teacher regularization 강도 $\beta\in\{0,0.1,0.25,0.5\}$ sweep. $\pi$-Distill은 teacher 학습 시($\alpha>0$) **$\beta>0$가 안정화와 peak 성능에 필수** (21개 중 17개 설정에서 best). OPSD는 $\beta$ 민감도가 낮음 (정보량·KL이 더 중요).

KL penalty $\beta$별 학습 곡선

![](../images/2026-12-16/image-20261219165531294.png)

# 9. Conclusion & Limitations

**Conclusion**
- $\pi$-Distill, OPSD 두 알고리즘으로 train-time PI를 활용해 inference 시 PI가 없어도 개선된 policy 생성. frontier model의 CoT가 가려진 distillation 설정에서, **proprietary reasoning trace의 부재가 제약이 아님**을 입증 — action alone으로도 full CoT 가정 baseline을 능가.

**Limitations** (저자 명시)
- 모든 PI를 frontier model trace에서 변환해 얻음. frontier 접근도 ground-truth도 없을 때 유용한 PI를 얻는 법은 미해결 (동시기 Hübotter et al. 2026이 self-reflection으로 접근).
- 실험이 $\le$ 8B 파라미터 모델로 제한 → 추가 scaling 필요.
- section 7 분석이 observational study라 변수를 체계적으로 통제하지 못함.

**Takeaways**
- **CoT가 가려진 frontier distillation에서 "action-only PI"만으로 충분** — reasoning trace를 베낄 필요 없이, 성공한 행동 자체가 강력한 학습 신호.
- **teacher/student 파라미터 공유 + joint 학습($\pi$-Distill, $\alpha=0.5$)이 가장 robust**. 독립 학습의 off-policy 불안정성을 피함.
- **standard RL은 OOD에서 base보다 열화**하지만, PI 기반 기법은 forgetting이 훨씬 적음.
- $\pi$-Distill은 KL(분포 shift)이, OPSD는 PI 정보량이 성공을 좌우하는 서로 다른 레버를 가짐.
- SFT+RL의 checkpoint sweep 없이 **단일 phase**로 더 좋은 성능 → 실무 파이프라인 단순화.
