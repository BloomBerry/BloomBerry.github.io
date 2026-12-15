---
title: "[Agent] Meta-Harness: coding agent가 과거 harness의 code·score·trace 전체를 filesystem으로 뒤져가며 harness를 end-to-end로 최적화"
---



# [Agent] Meta-Harness: coding agent가 과거 harness의 code·score·trace 전체를 filesystem으로 뒤져가며 harness를 end-to-end로 최적화

- paper: https://arxiv.org/pdf/2603.28052
- webpage: https://yoonholee.com/meta-harness/
- github: https://github.com/stanford-iris-lab/meta-harness-tbench2-artifact
- COLM 2026 (인용수: 433회, '26-12-15 기준)
- 저자: Yoonho Lee, Roshen Nair, Qizheng Zhang, Kangwook Lee, Omar Khattab, Chelsea Finn (Stanford / KRAFTON / MIT)
- downstream task: online text classification (LawBench, Symptom2Disease, USPTO-50k + OOD 9종), retrieval-augmented IMO-level math reasoning, agentic coding (TerminalBench-2)
- 주요 용어
  - **Harness $H$**: LLM을 감싸서 **무엇을 저장·검색·제시할지** 결정하는 stateful program (prompt 구성, retrieval, memory, orchestration logic). 동일 모델에서도 harness에 따라 최대 6× 성능 차이
  - **Harness optimization**: 고정된 모델 $M$과 task 분포 $\mathcal{X}$에 대해 $H^*=\arg\max_H \mathbb{E}_{x\sim\mathcal{X},\tau\sim p_M(H,x)}\,r(\tau,x)$. 여러 목표(accuracy, context cost)는 Pareto dominance로 비교
  - **Meta-Harness**: harness를 최적화하는 harness. **coding agent proposer**(Claude Code + Opus-4.6)가 과거 모든 후보의 source code·score·execution trace가 쌓인 **filesystem $\mathcal{D}$**를 `grep`/`cat`으로 선택적으로 읽고 새 harness를 제안하는 outer loop
  - **Search set**: search 중 후보 harness를 평가하고 feedback을 만드는 task subset. proposer는 test set 결과를 절대 보지 않음
  - **MTok/iter**: artifact 1회 평가가 만드는 진단 context 양. 기존 text optimizer는 0.002–0.026 MTok, Meta-Harness는 최대 **10 MTok** (≈ 1,000× 이상)

# 1. Motivation

- LLM 시스템 성능은 weight뿐 아니라 **harness**에 크게 좌우 — 같은 benchmark에서 harness만 바꿔도 6× 차이. 그런데 harness engineering은 여전히 사람이 실패를 보고 heuristic을 고치는 수작업
- 자연스러운 출발점인 **text optimizer**(OPRO, TextGrad, AlphaEvolve, GEPA, Feedback Descent, TTT-Discover 등)는 feedback을 과하게 압축
  - 현재 후보만 보거나(memoryless), scalar score에만 의존하거나, 짧은 template/LLM 요약으로 제한
  - optimization step당 context가 100–30,000 token 수준
- 하지만 harness는 **long-horizon**: 무엇을 저장/언제 검색/어떻게 제시할지의 한 선택이 수십 step 뒤 행동에 영향 $\to$ 압축된 feedback으로는 downstream 실패를 앞선 harness 결정까지 역추적 불가
- retrieval/memory 연구의 교훈: 큰 context는 한 prompt에 몰아넣기보다 **adaptive하게 접근**해야 함

  $\to$ **raw history 전체를 filesystem에 두고, coding agent가 필요한 것만 골라 읽으며 harness code 자체를 고치게 하자**

Left: text classification에서 harness 평가 횟수 대비 best 성능 — Meta-Harness vs TTT-Discover/OpenEvolve/ACE, Right: TerminalBench-2 Claude Haiku 4.5 harness 비교

![](../images/2026-12-15/image-20261215150355796.png)

# 2. Contribution

1. **Meta-Harness 제안**: parent-selection rule이나 mutation operator 없이, coding agent proposer에게 과거 code·score·trace의 **무제한 filesystem 접근**만 주는 최소 구조의 harness search outer loop
2. **Online text classification**: SOTA context management(ACE) 대비 **+7.7pp**, context token은 **4× 적게**(11.4K vs 50.8K). 기존 text optimizer의 최종 성능을 **4번의 평가**만에 도달(10× 빠름), 최종 정확도는 10pp 이상 높음
3. **Retrieval-augmented math**: 찾아낸 단일 retrieval harness가 200개 IMO-level 문제에서 **5개 held-out 모델 평균 +4.7pp**
4. **TerminalBench-2**: Opus 4.6에서 **76.4%**(Terminus-KIRA 74.7% 능가, Opus 4.6 agent 중 #2), Haiku 4.5에서 **37.6%**(Haiku 4.5 agent 중 #1)
5. Ablation으로 **raw execution trace 접근이 핵심**임을 확인 (요약은 대체 불가)

# 3. Related Works

text optimizer 비교: history 범위, log 내용, MTok/iter

![](../images/2026-12-15/image-20261215150607040.png)

- **External memory & adaptive access** (RAG, IRCoT, MemGPT, Recursive LM): 큰 외부 자원을 adaptive하게 접근 $\to$ Meta-Harness는 이 접근 패턴을 **harness engineering의 history**에 적용
- **Executable code search** (FunSearch, ADAS, AFlow, MemEvolve 등): 고정 scaffold 안의 함수 진화, meta-agent, workflow graph 탐색 $\to$ Meta-Harness는 고정 scaffold·archive·persistent memory 없이 **전체 harness 구현**을 탐색
- **Text optimization** (ProTeGi, TextGrad, OPRO, GEPA, AlphaEvolve/OpenEvolve, Feedback Descent): aggregate score/요약에만 반응 $\to$ Meta-Harness는 실패 example과 trace를 직접 추론해 targeted edit
- 큰 틀에서는 credit assignment / meta-learning을 weight가 아니라 **harness 수준**에서 수행하는 것

# 4. Method: Meta-Harness

search loop: (1) agent가 과거 후보의 code·trace·score가 담긴 filesystem을 읽고 새 harness 제안 $\to$ (2) 평가 $\to$ (3) 모든 log를 새 directory에 저장, 반복)

![](../images/2026-12-15/image-20261215150910722.png)

## 4.1 Search loop

- **단일 coding-agent proposer** + 계속 커지는 filesystem $\mathcal{D}$ (feedback channel)
  - 각 평가된 harness마다 directory 하나: source code, score, execution trace(prompt, tool call, model output, state update)
  - $\mathcal{D}$는 proposer context보다 훨씬 크므로 `grep`, `cat` 같은 terminal tool로 조회
- proposer가 **어떤 과거 artifact를 볼지, 어떤 failure mode를 고칠지, local edit vs 대규모 rewrite**를 스스로 결정 — 개선 로직을 외부 search loop에 hard-code하지 않음
- population $\mathcal{H}$와 Pareto frontier는 유지하지만 **parent-selection rule 없음**. 고정 iteration 후 Pareto frontier만 test set 평가
- 설계 철학: search heuristic을 고정하지 않으므로 **coding agent가 강해질수록 자동으로 좋아짐**

Meta-Harness outer loop: 초기 population 평가 $\to$ 매 iteration proposer가 $\mathcal{D}$ 조회 후 $k$개 harness 제안 $\to$ interface validation 통과 시 평가·저장 $\to$ Pareto frontier 반환

![](../images/2026-12-15/image-20261215151553398.png)

## 4.2 Code-space search의 장점

- trace를 보면 harness가 **실패했다는 사실뿐 아니라 왜, 어떤 앞선 설계 때문인지** 추론 가능 $\to$ confounded edit 식별, causal change 분리, 반복 regression 후 안전한 수정으로 전환
- template 채우기/predefined mutation이 아니라 retrieval·memory·prompt 구성 logic부터 **전체 program rewrite**까지 가능
- harness를 program으로 표현하는 것 자체가 regularization: coding model은 brittle한 hard-code보다 **coherent하고 재사용 가능한 algorithm**을 제안하는 경향
- action space가 frontier coding assistant가 학습된 read–write–execute workflow와 정렬

## 4.3 구현

- harness = **single-file Python program** (task별 prompting, retrieval, memory, orchestration)
- proposer = **Claude Code + Opus-4.6**, 어디에 harness를 쓰고, 과거 harness/trace를 어떻게 보고, 무엇을 수정할 수 있는지 적은 **최소한의 domain skill**로 안내
- base model $M$은 domain별로 다르며 항상 frozen
- 일반적인 run: **20 iteration, ~60 harness 평가**, wall-clock 수 시간
- 저자 각주: 이 workflow는 **2026년 초 coding agent 능력 향상 이후에야 실용적**이 되었다고 판단

# 5. Experiments

- 비교 대상: (1) **Human-designed harness** (zero/few-shot, ACE, MCE, Terminus 등), (2) **Program-search method** (Best-of-N, OpenEvolve, TTT-Discover, GEPA) — 같은 proposer(Opus-4.6 max reasoning), 같은 평가 budget, search-set 성능만으로 선택

## 5.1 Online text classification

- Setup (ACE/MCE 설정): LLM이 labeled example을 하나씩 받으며 memory 갱신, held-out test로 평가. classifier = **GPT-OSS-120B**
- 데이터: **LawBench**(215 class 죄명), **Symptom2Disease**(22 class), **USPTO-50k**(180 class precursor reactant)
- 초기 population: zero-shot, few-shot, ACE, MCE. **20 iteration × 2 후보 = 40 harness**

3개 dataset test 정확도와 추가 context token

![](../images/2026-12-15/image-20261215153729585.png)

- ACE 대비 **+7.7pp**, MCE 대비 **+8.6pp**, context는 ACE의 ~1/4 $\to$ 성능 향상이 더 많은 context 때문이 아님

accuracy vs 추가 context Pareto frontier — Meta-Harness가 모든 비교 방법보다 우월한 frontier

![](../images/2026-12-15/image-20261215153811079.png)

- 원하는 trade-off만 알려주면 proposer가 frontier 전 구간의 harness를 찾아 **매끄러운 accuracy–context Pareto curve** 형성

**vs Text optimizers**

text optimizer별 search set 정확도: median / best

![](../images/2026-12-15/image-20261215153937087.png)

online text classification에서 평가 횟수 대비 search-set best-so-far 정확도 — Meta-Harness가 4회 평가 안에 OpenEvolve/TTT-Discover 최종치 도달

![](../images/2026-12-15/image-20261215154031012.png)

- OpenEvolve/TTT-Discover의 최종 성능을 **0.1× 평가 횟수**로 달성, 최종 정확도는 **10pp 이상** 높음
- 이 setting은 가장 context가 작은 환경 $\to$ 구조가 무거운 optimizer가 여기서도 뒤처지면 더 어려운 regime에서는 격차가 커질 것

**Proposer interface ablation**

proposer가 접근 가능한 정보 ablation: scores / code / summary / traces

![](../images/2026-12-15/image-20261215154215074.png)

- full interface의 **median 후보가 ablation들의 best 후보보다 높음**
- LLM 요약은 누락 신호를 복구하지 못하고 오히려 진단에 유용한 detail을 지워 **best가 더 낮아짐**(41.3 $\to$ 38.7) $\to$ **raw execution trace 접근이 핵심 요소**

**OOD dataset 일반화** (search 중 본 적 없는 9개 dataset)

OOD text classification 9개 dataset 정확도와 평균 context

![](../images/2026-12-15/image-20261215154247275.png)

- 평균 **73.1%**로 ACE(70.2%) 대비 +2.9pp, 9개 중 6개에서 최고
- few-shot을 32개 이상으로 늘리면 9개 중 7개 task에서 오히려 하락 $\to$ 단순히 example을 더 넣는 것이 답이 아님

## 5.2 Retrieval-augmented math reasoning

- 동기: 수학 풀이는 재사용 가능한 proof pattern을 공유하지만, retrieval은 reasoning-intensive math에서 잘 안 통했음 — naive retrieval은 **맞는 trace를 맞는 형태로** 가져오지 못함 $\to$ retrieval 추가 자체보다 **올바른 retrieval policy 발견**이 관건
- **Corpus**: 8개 open dataset의 **535K** 풀이된 문제 (table10), 평가 benchmark와 search set에 대해 exact prefix + fuzzy Jaccard(0.8)로 decontamination
- **Search**: OlympiadBench + Omni-MATH hard **250문제** search set, **40 iteration, 109 후보**, GPT-OSS-20B 기준으로 단일 harness 선택
- **Test**: IMO-AnswerBench / IMO-ProofBench / ArXivMath의 **200문제** (table11), search에 안 쓴 4개 모델 포함 5개 모델, 문제당 3 sample pass@1

200개 IMO-level 문제 retrieval-augmented 결과, 5개 모델

![](../images/2026-12-15/image-20261215154411047.png)

- 5개 모델 **모두**에서 no-retrieval 대비 향상, 평균 **+4.7pp**, BM25 대비 +1.3pp
- Dense retrieval / random few-shot은 일부 모델에서 regression이 있지만 Meta-Harness는 없음
- 별도 dense encoder 없이 **BM25 stack 위에서 code만 바꿔서** 얻은 결과

## 5.3 Agentic coding: TerminalBench-2

- 89개 long-horizon 자율 실행 task. 초기 population: **Terminus 2**, **Terminus-KIRA**
- **search와 최종 평가를 같은 89 task에서 수행** (discovery problem으로 취급) — 공개 leaderboard 팀들도 benchmark별 harness 반복을 하고, 분할 시 search 신호가 약해지기 때문. 과적합은 manual inspection + regex 기반 task-specific 문자열 leakage 감사로 점검

TerminalBench-2 pass rate: Claude Opus 4.6 / Haiku 4.5 harness별

![](../images/2026-12-15/image-20261215154540897.png)

- Opus 4.6: **76.4%**, Terminus-KIRA(74.7%) 능가, #2. #1 ForgeCode(81.8%)는 공개 코드만으로 재현 불가했다고 언급
- Haiku 4.5: **37.6%**, 다음인 Goose(35.5%) 대비 +2.1pp, **#1**
- 약한 모델에서 harness 개선 효과가 더 큼

# 6. Analysis: proposer는 실제로 무엇을 하나

## 6.1 File access 통계 (TerminalBench-2, 10 iteration)

proposer file access 통계

![](../images/2026-12-15/image-20261215154639517.png)

- iteration당 median **82개 file** 읽음 (69–99), harness source **41%** / execution trace **40%** / score 요약 6% / 기타 13%
- 가장 최근 parent만 보는 게 아니라 history 대부분을 보는 **non-Markovian** 접근, step당 20개 이상의 과거 후보 참조

## 6.2 Prior failure에 대한 causal reasoning (search log)

- **Iter 1–2**: CMDEND marker 누출 제거 + loop breaker, double-confirmation 제거 같은 그럴듯한 구조 fix를 **cleanup 지향 prompt 변경과 함께** 넣음 $\to$ 둘 다 baseline 64.4%에서 크게 하락(58.9%, 57.8%)
- **Iter 3**: proposer가 **confound를 식별** — "공통 요인은 bugfix가 아니라 prompt 변경. cleanup 지시가 필요한 state를 지우게 만든다" $\to$ prompt를 원복하고 구조 fix만 테스트 $\to$ 63.3%(−1.1pp), confound 진단을 뒷받침
- **Iter 4–6**: completion state machine 직접 수정, smart-waiting 등 시도했지만 계속 regression $\to$ "prompt와 completion flow 수정은 고위험"이라는 경험적 교훈 획득
- **Iter 7 (winner)**: control loop을 건드리지 않고 **loop 시작 전 정보를 추가하는 purely additive** 변경 — environment snapshot을 첫 prompt에 주입 $\to$ run 내 최고
- **Iter 8**: 독립적인 두 fix(env snapshot + marker stripping)를 조합 시도
- **Iter 10**: 다른 search run의 결과("service artifact cleanup 금지가 +18pp")를 **cross-run transfer**

  $\to$ 압축된 feedback optimizer로는 불가능한, full-history 접근이 가능하게 하는 causal reasoning

# 7. Discovered harnesses

**Text classification** — 단일 정책이 아니라 memory 기반 harness **family**를 발견

main search의 Pareto-optimal variant 8개: 정확도 vs context

![](../images/2026-12-15/image-20261215154915780.png)

- **Draft Verification** (최저 context, Avg 40.1 / Ctx 5.4K): top-5 유사 example로 draft label $D$ $\to$ $D$에 조건부로 **confirmer 5개(= D)와 challenger 5개(≠ D)** 재검색 $\to$ 유지/수정. 두 번째 retrieval이 query와 draft 둘 다에 의존해 **현재 추측을 겨냥한 반례** 제시

Draft-verification classification harness 흐름

![](../images/2026-12-15/image-20261215154855383.png)

- **Label-Primed Query** (최고 정확도, Avg 48.6 / Ctx 45.5K chars): 한 번의 큰 call — (1) 유효 label 전체 나열(label primer), (2) label별 query-relevant example 1개(coverage), (3) 매우 비슷하지만 label이 다른 **contrastive pair**. TF-IDF retrieval + query-anchored pairing

Label-primed query-anchored classification harness 구조

![](../images/2026-12-15/image-20261215155354582.png)

dataset별 search-set vs test 정확도 산점도

![](../images/2026-12-15/image-20261215155436278.png)

**Math retrieval** — lexical router가 문제를 4개 route 중 하나로 배정, 모두 BM25 (LaTeX token 보존 tokenizer)

- Combinatorics: BM25@20 $\to$ 8개로 dedup $\to$ lexical score + 난이도 rerank $\to$ top 3
- Geometry: hard NuminaMath reference 1개 + raw BM25 이웃 2개 (rerank 없음)
- Number theory: BM25@12 $\to$ lexical + 난이도 + **풀이 앞부분에 technique을 명시하면 bonus** $\to$ top 3
- Algebra/Other: BM25@10 $\to$ rerank, top score 집중도에 따라 **adaptive K**
- 최종 harness는 proposer가 **두 성공 lineage를 자율적으로 merge**한 결과 (geometry route와 combinatorics route가 각각 다른 계보에서 옴)

발견된 math retrieval harness: lexical router + 4개 subject별 retrieval policy

![](../images/2026-12-15/image-20261215155819276.png)

**TerminalBench-2** — Terminus-KIRA(native tool calling, 30KB output cap, multi-perspective completion checklist) 위에 **environment bootstrapping** ~80줄 추가

- agent loop 전 compound shell command 1회로 working dir, `/app` listing(20개까지), 사용 가능 언어·버전(Python, GCC, Node, Java, Rust, Go), package manager(pip, apt), memory를 수집해 첫 prompt에 주입. 15초 timeout, 실패 시 조용히 무시
- 초기 2–4 turn의 환경 탐색 낭비 제거. KIRA 대비 89개 중 **7개 task**에서 이득 (protein-assembly, path-tracing 등 — 도구 존재 여부를 미리 가정할 수 없는 task)

발견된 TerminalBench-2 harness: env bootstrap(발견 요소) + KIRA 상속 요소

![](../images/2026-12-15/image-20261215155844752.png)

**Appendix 데이터**: table10 첨부 (math retrieval corpus 구성, 총 535,356문제) / table11 첨부 (200문제 IMO-level 평가셋 구성: IMO-AnswerBench 100, IMO-ProofBench 60, ArXivMath Dec 17, Jan 23)

**실전 팁 (Appendix D)**
- **skill 작성이 가장 큰 lever**: 진단 절차가 아니라 금지사항·산출물·목표를 제약. iteration 수나 population 크기보다 skill 수정 효과가 큼. 본 run 전 3–5 iteration짜리 짧은 run으로 skill 디버깅
- baseline이 어려워하는 **작고 discriminative한 search set** (run당 ~50회 full eval 가능하도록; classification 50–100개, math 88문제)
- JSON·계층 구조·일관된 이름으로 log 저장, Pareto frontier/top-k/diff를 보여주는 작은 CLI가 도움
- 비싼 benchmark 전 import·instantiate·호출만 하는 경량 validation, 평가는 proposer 밖에서 자동화

# 8. Conclusion & Limitations

- Meta-Harness의 핵심 이점은 code search 자체보다 **과거 진단 경험에 대한 선택적 접근** — raw code, trace, 실패를 보고 무엇을 바꿀지 가설을 세우고 검증
- 발견된 harness는 OOD dataset(table5)과 unseen model(table6)로 transfer, 수 시간 run으로 **읽을 수 있고 재사용 가능한** 전략 산출. code-space overfitting(brittle if-chain, hard-coded mapping)은 weight-space보다 **눈으로 검사 가능**
- Bitter lesson 패턴: search space가 열리면 강한 범용 agent가 hand-engineered solution을 넘어섬
- 한계 / 주의점
  - **단일 proposer(Claude Code + Opus-4.6)**로만 검증 — proposer agent별 효과 차이는 future work
  - TerminalBench-2는 **search와 평가가 같은 89 task** (discovery 설정) $\to$ 발견된 harness가 해당 regime에 특화됨을 저자도 인정. leakage는 manual/regex 감사로만 점검
  - proposer step당 최대 10 MTok 수준의 context를 소모하는 비용 측면은 정량 분석이 제한적
  - workflow가 2026년 초 이후 coding agent 능력에 의존 — 약한 proposer에서의 작동 여부 미확인
  - future work: **harness와 model weight의 co-evolution**

## Takeaways

- harness 최적화에서 병목은 search 알고리즘이 아니라 **proposer가 보는 정보의 양과 형태** — 요약은 trace를 대체하지 못하고 오히려 해로울 수 있음 (best 41.3 vs 38.7 vs 56.7)
- 정교한 evolutionary 구조 없이 **filesystem + 강한 coding agent + 좋은 skill**만으로 10× 빠르고 10pp 높은 결과
- proposer가 confound 식별 $\to$ 고위험 영역 회피 $\to$ additive 변경 선택처럼 **사람 엔지니어와 유사한 causal debugging**을 보임
- 발견된 harness들은 contrastive example, draft-then-verify, subject routing, env snapshot처럼 **해석 가능하고 transfer되는 전략**
- 약한 모델(Haiku 4.5)일수록 harness 최적화의 상대적 이득이 큼
