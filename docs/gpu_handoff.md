# GPU 런 지시서 — cartcell MHC-II predictor

작성: **2026-12-22** · 대상: RTX 4090 머신에서 다음 런을 돌릴 사람(또는 나 자신)

> **먼저 읽을 것.** 이 문서의 **이전 판(같은 파일명)은 폐기됐습니다.** 그 판은
> *"세 모델 × 5-fold × 400 epoch 재학습이 한 번도 안 돌았으니 GPU 머신에서 처음
> 돌려라"*로 썼는데, **틀렸습니다** — 그 재학습은 **2026-11-22에 이미 끝났고**
> (600 epoch, 13시간 1분), 그 뒤로 복제 런 2회와 진단 프로브까지 돌았습니다.
> 이전 판은 **한 달 뒤처진 로컬 클론만 보고** 쓴 것입니다. 왜 그렇게 됐는지는
> §1에 남겨 둡니다 — 같은 사고를 또 내지 않기 위해서입니다.
>
> 전체 기록은 [`project_status.md`](project_status.md)가 기준 문서입니다(3,506줄).
> 이 문서는 거기서 **"다음에 GPU에서 무엇을 어떻게 돌리는가"만** 뽑은 실행
> 지시서입니다. 아래 §5.x 표기는 전부 그 문서의 절 번호입니다.

---

## 1. 가장 먼저: 로컬 클론을 동기화하세요

```bash
cd cartcell-mhc2-predictor
git fetch origin
git status -sb
```

2026-12-22 기준 이 클론의 상태는 **`[ahead 3, behind 25]`** 였습니다.
`origin/main`에 11/21 ~ 12/07의 작업 25커밋이 들어 있고, 로컬에는 그게 없었습니다.
**동기화 전에는 어떤 판단도 하지 마세요.** 이전 판이 통째로 틀린 단 하나의 이유가
이것입니다.

로컬에만 있는 3커밋(원격에 없음, 확인함):

| 커밋 | 내용 | 처리 |
|---|---|---|
| `9ed8756` | placeholder-era 리포트를 `deprecated_placeholder_era/`로 격리 + 실서열 ensemble/LOMO 재실행 | **주의** — 원격은 그 디렉터리들을 최상위에 둔 채 한 달간 작업을 이어갔습니다. 이동이 지금도 맞는지 확인 후 병합 |
| `dee01a4` | NetMHCIIpan 제출 입력 13,184쌍 | 그대로 살려도 무방 |
| `6d8c25f` | GPU handoff 문서(= 폐기된 이전 판) | 이 문서로 대체 |

---

## 2. 지금까지 GPU에서 돌아간 것

**이 기계는 이미 세팅돼 있고 두 번의 대형 런을 끝냈습니다.** 환경 구축 절차는
필요 없습니다.

| 런 | 날짜 | 내용 | 실측 시간 | 산출물 |
|---|---|---|---|---|
| **gpu600** | 11/21 15:28 → 11/22 04:29 KST | 3모델 × 5 fold × **600 epoch**, AUPRC 선택 | **13 h 01 m**, exit 0 | `reports_*_gpu600/` |
| **rep2** (2차 전체 복제) | 12/07 | 같은 프로토콜 1회 재실행 (재현성 측정) | **약 13 h** | `reports_{phase2,phase3,norouting}_rep2/` |
| rep1 (1차 복제) | 12/06 | **프로토콜 위반으로 폐기** — 드라이버가 `PHASE2_CONFIG`을 빠뜨려 Phase2가 50 epoch·composite로 돌았고 두 capsule arm이 거기서 warm-start | 10 h 낭비 | — |
| 동결 trunk 프로브 | 12/05, 12/07 | 추가 학습 없음, 저장된 가중치로 forward + 작은 head만 | 조합당 ~30 m, 총 ~2 h | `reports_trunk_probe/` |

### 실측 per-epoch (bs=32, RTX 4090)

| 모델 | CPU s/epoch | **GPU s/epoch** | 배속 |
|---|---|---|---|
| Phase2 | ~49 | **3.86** (trace 전수 평균, gpu600 3.87 / rep2 3.85) | 12.7× |
| Phase3 | ~64 | **5.89** (rep2 trace 전수 평균) | 10.9× |
| no-routing | ~50 | **5.94** (rep2, **fold4 제외**) | 8.4× |

> **no-routing을 6.36에서 5.94로 정정했습니다 (2026-12-23).** rep2 norouting의 전체
> 평균은 6.51인데, fold별로 쪼개면 **fold4 혼자 8.82**이고 거기서 600 epoch 중
> **375개(62.5%)가 8초를 넘습니다** — fold0–3은 5.80–6.03이고 8초 초과가 **0개**입니다.
> 즉 6.36/6.51은 모델 비용이 아니라 §4.3(c)가 적은 **GPU 경합 한 폴드**를 평균에 넣은
> 값입니다. Phase3도 fold4에 같은 현상이 있지만 4.2%로 경미해 5.89가 그대로 유효합니다.
> **비용 추정에는 5.94를, 경합 재발 리스크에는 폴드당 +1시간(2.88 s × 1200)을 쓰세요.**

> 🔁 **2026-12-25 재측정으로 이 표의 phase3/no-routing 칸은 넘어갔습니다 — §4.1a 끝 참조.**
> p1200 런에서 arm당 6,000 epoch을 경합 없이 측정하니 **median 7.00 (phase3) vs
> 5.00 (no-routing)**, 즉 routing이 **+40%**입니다. 위의 5.89 ≈ 5.94는 no-routing
> 쪽이 경합 폴드로 부풀려져 생긴 착시였습니다. 새 비용 추정에는 7.00/5.00을 쓰고,
> 위 표는 gpu600·rep2 런의 실측 기록으로만 읽으세요.

**GPU utilization은 median 34%입니다**(30회 샘플, min 30 / max 44). 병목은 4090이
아니라 `batch_size = 32`입니다 — 데이터셋 전체가 89.6 MB라 1.3초면 GPU에 올라가고,
GPU 상주 인덱싱 + bs=256이면 9.2배, bs=1024면 37배 빨라집니다.
**그래도 bs=32를 유지합니다**(§5.9). §5.6–5.8의 프로브가 전부 bs=32였고, 배치·lr을
바꾸면 "예산이 만든 착시"라는 현재 결론에 **두 번째 변인**이 들어갑니다.

---

## 3. 현재 결론 — 이전 판이 적은 것과 다릅니다

이전 판은 §4·§6의 결론을 "예산과 무관하므로 재학습해도 안 바뀐다"고 적었습니다.
**세 건이 바뀌었습니다.**

| 이전 판이 적은 것 | 현재 (GPU 5-fold 실측) |
|---|---|
| core 추적이 랜덤 null과 구분 안 됨 (0.412 vs null 0.416) | **"null 0.416" 폐기.** 열거 기준 B 대비 **3.13–3.23배**, 기준 A 대비 7.6–7.8배 — 세 모델 전부 chance를 명확히 넘습니다. 모델 간 차이는 **flank 축에서는** 없지만, **allele 축에서는 0.065 대 0.223으로 3.4배** 벌어집니다(§5.16c) — 축을 붙이지 않은 "차이 없음"은 쓸 수 없습니다 |
| routing 기여 0 (+0.002, p=.373) | **회귀 기여는 작지만 0이 아닙니다.** `no-routing − Phase3`의 r이 세 선택 규칙 전부 음수(−0.0014 / −0.0150 / −0.0104), 즉 **routing을 끄면 r이 0.001~0.015 떨어지고** 셋 중 둘에서 p=.001. **분류 기여는 진술 불가입니다** — 복제에서 부호가 뒤집혔고(§5.14), 1200 런에서도 AUROC 기여가 **−0.0140 → +0.0231**로 뒤집혔습니다(§5.17c). 그리고 **routing은 공짜가 아닙니다 — median epoch +40%**(§5.17d) |
| 회귀는 CapsNet, 분류는 CNN | **"회귀는 CapsNet"은 철회.** 회귀 우위의 **부호를 선택 규칙이 결정**합니다 — AUPRC 기준 +0.0376, 복합 기준 −0.0138, r 최대 −0.0056. **두 부호 모두 p=.001로 0을 배제**합니다. 분류 열세만 6/6 칸에서 일관(Phase2 우위) |
| — | **파이프라인이 비결정적입니다**(§5.14). 같은 설정·같은 seed로 4번 돌리면 4번 다름. 보고된 CI·p는 **체크포인트 고정 후 test 행만 재표집**한 것이라 **학습 런 분산을 포함하지 않습니다** |

성능 표(AUPRC 선택, 5-fold 앙상블, test 6,407행):

| 모델 | AUROC | AUPRC | Pearson r | MSE |
|---|---|---|---|---|
| Phase2 | **0.9107** | **0.4616** | 0.7111 | 0.0377 |
| Phase3 | 0.8746 | 0.4188 | **0.7487** | **0.0311** |
| no-routing | 0.8606 | 0.4256 | 0.7474 | 0.0312 |

> **표기 규약 — 섞으면 안 되는 두 추정기.** 위 숫자는 전부 **5-fold 앙상블**
> (5개 fold 모델의 예측을 평균한 뒤 지표 계산)입니다. §5.12 프로브 숫자는
> **per-fold 평균**이라 **같은 비교에 넣을 수 없습니다.**
>
> **부호 규약은 `no-routing − Phase3` 한 방향뿐입니다**(2026-12-06 단일화).
> 음수 = routing을 끈 쪽이 낮다 = routing에 유리. `phase3 − norouting`으로
> 뒤집어 쓰는 표기는 **금지**입니다 — 두 규약을 섞은 것이 §5.10의 원래 오류였고,
> 그 때문에 감사가 §5.14의 라벨 오류를 잡지 못했습니다.

---

## 4. 다음 GPU 런 — 사전 등록 규칙이 지정한 것

### 4.1 1순위: Phase3 + no-routing 1200 epoch × 5 fold (약 20.2 h)

**이건 선택이 아닙니다.** §5.9의 미수렴 규칙(선택 epoch ≥ 540이면 예산을 늘린다)이
`phase3/rmax`에서 두 독립 런 모두 발동했습니다. **분기 판정 기준은 §5.14에 실행
전에 기록돼 있습니다.**

| 항목 | 값 | 이유 |
|---|---|---|
| arm | **phase3 + no-routing 둘 다** | 두 arm 모두 규칙 발동 (phase3 1/5 → 4/5, no-routing 0/5 → 1/5) |
| epochs | **1200** | — |
| **warm-start 출처** | **원본 `reports_phase2_gpu600/checkpoints/phase2_fold{k}.pt` 고정** | 이 런이 답하는 건 r 최대의 **수렴성**. warm-start를 바꾸면 새 draw 교란이 들어갑니다 |
| 판정 임계값 | **1080** (= 1200의 90%, 540/600과 같은 비율) | 5 fold 전부 < 1080이면 "600이 부족했던 것", **1 fold라도 ≥ 1080이면 r 최대는 수렴 기준으로 사용 불가 확정** |
| 비용 | phase3 1200×5×5.89 s ≈ 9.8 h + no-routing 1200×5×5.94 s ≈ 9.9 h = **19.7 h** | trace 전수 평균(§2 정정 반영). 평소 창이면 **2박**, 12/25 휴일 등록으로 이번엔 **1회 연속** — (c-2) |

```bash
cd codes/custom_codes
mkdir -p logs

# nvidia-smi를 먼저 남깁니다 (§4.3)
nvidia-smi > logs/p1200_nvidia_start.txt

TRACE=1 EPOCHS=1200 OUT_DIR=reports_phase3_p1200 \
  PHASE3_CONFIG=config/phase3_gpu600.json \
  PHASE2_CKPT_DIR=reports_phase2_gpu600/checkpoints \
  python -u train_phase3.py 2>&1 | tee logs/p1200_phase3.log
```

```bash
TRACE=1 EPOCHS=1200 OUT_DIR=reports_norouting_p1200 \
  PHASE3_CONFIG=config/norouting_gpu600.json \
  PHASE2_CKPT_DIR=reports_phase2_gpu600/checkpoints \
  python -u train_phase3.py 2>&1 | tee logs/p1200_norouting.log
```

> 🚨 **이 런의 산출물은 argmax epoch 수렴 판정에만 씁니다.**
> 성능 셀(r, AUROC, AUPRC, MSE)을 600 런 표 **옆에 나란히 보고하지 마세요** —
> 예산도 warm-start 관계도 다릅니다. warm-start를 600 선택 체크포인트에 고정하면
> capsule arm의 누적 예산이 `Phase2_argmax + 1200`이 되어 **예산 비대칭이
> §5.13의 2.09배보다 더 벌어집니다.** 수렴 판정에는 무해하지만, 나중에 누가
> 1200의 r 값을 600 표 옆에 끌어다 쓰면 그게 다음 사고입니다.

### 4.1a 결과 — 2026-12-24 17:30 → 12-25 14:31, 12 단위 전부 exit 0

`night_runner.py --job p1200`이 휴일 창(목 17:30 → 월 07:30) 안에서 한 번도 끊기지
않고 돌았습니다. **실측 21.0 h** (예산 25.65 h, 기대 20.72 h). fold별 2.26–2.45 h
(phase3) / 1.81–1.86 h (no-routing), pooled 집계 각 20 s.

산출물 검증: 양쪽 `trace/phase3_fold{0..4}.jsonl`이 **각각 정확히 1200행**,
`config.epochs = 1200`, `routing_iters`는 phase3 **3** / no-routing **1**,
`warm_start_core_only = false`, `phase2_ckpt_dir = reports_phase2_gpu600/checkpoints`
— §4.1이 지정한 대로입니다. `reports_*_gpu600/`은 건드려지지 않았습니다.

#### 🚨 사전 등록 판정: **r 최대는 수렴 기준으로 사용 불가 — 확정**

§4.1의 판정 임계값은 "1 fold라도 r 최대 argmax ≥ 1080이면 사용 불가 확정"입니다.

| arm | fold별 r 최대 argmax | ≥1080 |
|---|---|---|
| phase3 (routing 3) | 468 / 417 / 802 / 950 / 477 | **0/5** |
| no-routing (routing 1) | **1175** / 203 / 312 / 623 / 506 | **1/5** |

no-routing fold0에서 발동했으므로 **사전 등록 규칙대로 확정입니다.** 실행 전에
적어 둔 기준이 판정했고, 결과를 보고 고른 기준이 아닙니다.

그리고 그 1175는 수렴이 아니라 **잡음을 집은 것**입니다. 같은 fold에서 r은
epoch 300–1199 구간 내내 **sd 0.0043**의 평평한 고원이고(스프레드 0.0285),
최대값의 0.002 안에 드는 epoch이 1200개 중 **6개**뿐입니다 — argmax가 구간 끝으로
흘러간 이유가 바로 이 평평함입니다. §3이 "r 최대는 예산이 만든 착시"라고 적은 것의
직접 증거입니다.

#### 예산은 애초에 병목이 아니었습니다

AUPRC(주 선택 기준) 기준으로, **10 fold 중 9개에서 뒤쪽 600 epoch이 앞쪽 600
epoch의 최고 점수를 한 번도 넘지 못했습니다.**

| arm | fold0 | fold1 | fold2 | fold3 | fold4 |
|---|---|---|---|---|---|
| phase3 best(0–599) → best(600–1199) | .341→.327 | .312→.296 | .346→.339 | .349→.335 | .432→.428 |
| no-routing | .382→.329 | .327→.307 | .352→.350 | .355→.353 | **.434→.444** |

유일한 예외(no-routing fold4, +0.010)도 내부 검증 점수에서만 올랐고 그 arm의
test 성능은 따라 오르지 않았습니다. **Phase3/no-routing에 1200 epoch을 다시 돌릴
이유는 없습니다.**

#### 성능은 움직이지 않았습니다 — **단 `reg_yhat` 한정입니다**

> ⚠️ **[한정 2026-12-27]** 아래 "±0.006 안쪽"은 **`reg_yhat`을 500 nM에서 자른
> 점수**에서만 참입니다. 사전 등록 라벨(8.71 nM)에 **분류 head**로 재면 AUPRC가
> **+0.027 / +0.031** 움직이고, routing의 AUROC 기여는 **−0.0140 → +0.0231**로
> 부호가 뒤집힙니다. 숫자와 해석은 `project_status.md` **§5.17c** —
> 그 차이에는 예산 효과와 재실행 변동이 섞여 있으므로 부호를 읽으면 안 됩니다.
> **점수 종류를 붙이지 않고 "성능은 안 움직였다"로 인용하지 마십시오.**

`deepmhcii_compare.py`로 같은 6,407행 위에서 `reg_yhat`을 다시 계산한 값입니다
(500 nM, pooled AUC / AUPRC / PCC):

| arm | pool AUC | pool AUPRC | pool PCC |
|---|---|---|---|
| phase3 600 | 0.8707 | 0.7937 | 0.7487 |
| phase3 **1200** | 0.8702 | 0.7971 | 0.7499 |
| no-routing 600 (repfull) | 0.8738 | 0.8006 | 0.7544 |
| no-routing **1200** | 0.8677 | 0.7914 | 0.7460 |
| phase2 600 | 0.8538 | 0.7670 | 0.7111 |
| **DeepMHCII (20-model)** | **0.9085** | **0.8535** | **0.8010** |

예산을 두 배로 준 효과는 ±0.006 안쪽이고, 우리 다섯 arm이 전부 들어가는 폭보다
**DeepMHCII와의 간격(0.035–0.055)이 여섯 배 이상 큽니다.** 8.71 nM 컷오프에서는
분류 head 기준 **phase2(0.9107)가 우리 중 1위**입니다 — capsule이 보태는 양이
검출되지 않습니다.

> no-routing 600 칸은 `repfull`이라 **warm-start 출처가 다릅니다**(`reports_phase2_repfull`
> vs `_gpu600`). 그 줄의 600↔1200 차이는 예산 효과와 warm-start 효과가 섞여 있으니
> 단독 인용 금지. 예산 효과를 깨끗하게 읽을 수 있는 건 warm-start가 같은 phase3
> 줄(0.8707 → 0.8702)뿐입니다.

#### per-epoch 재측정 — routing은 공짜가 아니었습니다

이 런은 두 arm이 같은 기계에서 연속으로, arm당 6,000 epoch 돌았습니다. 프로젝트에서
가장 깨끗한 타이밍 측정입니다.

| arm | median s/epoch | mean | >8 s epoch |
|---|---|---|---|
| phase3 (routing 3) | **7.00** | 7.03 | 1056/6000 |
| no-routing (routing 1) | **5.00** | 5.49 | 2/6000 |

§2의 5.89 vs 5.94("routing은 거의 공짜")는 **no-routing 쪽 숫자가 경합 폴드로
부풀려진 결과였습니다.** 경합이 거의 없는 이 측정에서 routing은 median 기준
**+40%**입니다. 비용 추정에는 이쪽을 쓰세요.

### 4.2 별개 런: Phase2 1200 epoch × 5 fold (약 6.5 h) — **섞지 마세요**

목적이 다릅니다. 4.1은 r 최대의 **수렴성**을, 이건 §5.12 (1)·(3b)의 **장기 학습
교란 분리**를 답합니다. 어느 쪽을 먼저 돌릴지는 아직 결정되지 않았습니다.

- **"600에서 이어서 600 더"는 구현 불가입니다.** `train_phase2.py:186`이
  `model.state_dict()`를 `if better:` 안에서만 저장하고 **optimizer 상태도
  epoch 600 가중치도 저장하지 않습니다.** scratch에서 1200을 다시 돌려야 합니다.
- 비용 1200 × 5 × 3.87 s = **약 6.5 h** (3.3 h도 6.7 h도 아닙니다 — 3.87 s가 trace 전수 평균).
- 설정은 `config/phase2_gpu600.json`에서 **`epochs`만 1200**으로, seed 42 / 같은
  KFold / bs 32 / λ_reg 0.5는 전부 동일.
- **epoch 600과 1200 양쪽에서 두 프로브를 모두 출력해야** 합니다(동결 trunk 선형
  프로브 + 동일 구조 MLP head 프로브, `diagnostics/probe_trunk_*.py`, 추정기는
  per-fold 평균). fold별 매칭 지점(주 기준 250/351/459/457/507, r 최대
  550/668/453/625/791)에서도. **600 지점은 §5.12 값과 일치해야 하므로 내장 검산이 됩니다.**

```bash
TRACE=1 EPOCHS=1200 OUT_DIR=reports_phase2_p1200 \
  PHASE2_CONFIG=config/phase2_gpu600.json \
  python -u train_phase2.py 2>&1 | tee logs/p1200_phase2.log
```

### 4.3 런 전후로 반드시 할 것

**(a) 프로토콜 정합성 확인 — rep1에서 10시간을 날린 지점입니다.**
첫 fold 로그의 첫 줄에서 `epochs`·`selected_on`이 의도와 맞는지 **즉시** 확인하세요.
전체 복제류 런이면 끝난 뒤 `diagnostics/full_replicate_delta.py`의 **(0)번 블록**이
세 arm 모두 `faithful`을 출력하는지 먼저 봅니다.

**(b) `PHASE3_CONFIG` / `PHASE2_CONFIG`을 빠뜨리지 마세요.**
기본 config는 50 epoch·composite 선택입니다. 빠뜨리면 **에러 없이** 엉뚱한 예산으로
돕니다. rep1이 정확히 이것 때문에 폐기됐습니다.

**(c) GPU 점유를 기록하세요 — 이 기계는 공용입니다.**
2차 복제 중 한 fold 안에서 epoch 시간이 5.56 s → 10.55 s로 **계단처럼** 꺾였습니다
(스로틀링이면 점진적이어야 하므로 배제됩니다). 지표에는 영향이 없지만 비용 추정이
무의미해집니다. **시작 직전 `nvidia-smi`를 로그에 남기고, 런 중 10분 간격으로 같은
출력을 파일에 덧붙이세요.**

```bash
( while true; do date >> logs/p1200_nvidia.txt; nvidia-smi >> logs/p1200_nvidia.txt; sleep 600; done ) &
```

**(c-2) 🕑 이 기계는 업무 시간에 GPU를 쓰면 안 됩니다 (2026-12-23 추가).**
소유자의 근무 시간이 **평일 08:00–17:00**이고 같은 4090을 업무에 씁니다. 따라서 런은
**평일 17:30 → 07:30과 주말 전체**로 제한됩니다(양옆 30분은 쿠션).

**휴일은 `night_window.HOLIDAYS`에 날짜를 직접 적습니다** (주말과 똑같이 취급).
**계산하지 않습니다** — 공휴일 달력을 넣으면 언젠가 소유자가 출근해 있는 날에 GPU를
내주게 되는데, 그게 이 모듈이 막으려는 유일한 실패입니다. 손으로 적어야 하는 날짜는
그 실수를 조용히 저지를 수 없습니다. 지난 날짜는 기록으로 남겨 둡니다.
현재 등록: **2026-12-25 (금, 크리스마스)** — 2026-12-24에 소유자가 쉰다고 확인.
이것 때문에 창이 **Thu 17:30 → Mon 07:30, 86시간 연속**으로 이어집니다.

**`run_gpu600.sh`를 그냥 실행하지 마세요** — 13시간짜리라 업무 시간을 덮습니다.
대신 `night_runner.py`가 큐를 **fold 단위로** 쪼개 창 안에서만 돌립니다.

```bash
cd codes/custom_codes
python night_runner.py --job p1200 --plan    # 큐 + 어느 밤에 뭐가 도는지, 실행 안 함
python night_runner.py --job p1200           # 여러 밤에 걸쳐 수행
python night_runner.py --job deepmhcii       # §5.0a 4–6단계 (6.2 h, 한 밤)
```

- **`--not-before HH:MM`**은 창이 열린 뒤에도 그 시각까지 **시작을 미룹니다.** 창은
  *허용* 시각이고 이건 소유자가 원하는 *시작* 시각이라, 저녁에 기계를 직접 쓸 때
  씁니다. 첫 단위에만 걸리고, 큐가 움직이기 시작하면 이후는 창만 봅니다. 창을
  **넓히지는 못합니다** — 가드 둘은 그대로입니다.
- **`--job deepmhcii`**는 clone 바깥의 `.venv39`(python 3.9.25 / torch 1.10.2)로
  clone에서 `main.py`를 돌립니다. 단위는 fold가 아니라 **단계**이고, 완료 판정은
  산출물이 아니라 러너가 rc 0에서 쓰는 **stamp 파일**입니다
  (`logs/stamps/deepmhcii_<stage>.done`) — `output_res`가 20개 앙상블 중 **첫** 번째
  뒤부터 결과 파일을 쓰기 때문에, 산출물만 봐서는 "완료"와 "중단"이 구분되지
  않습니다. 큐를 만들기 전에 인터프리터·config·입력 7개의 존재를 먼저 확인하므로,
  빠진 게 있으면 창이 열릴 때가 아니라 **즉시** 실패합니다.

- **단위 = fold 1개** (1200 epoch 기준 약 2시간). `ONLY_FOLDS`와
  `resume_utils.fold_is_done`이 이미 있어서 가능한 것이고, **epoch 단위 resume은
  없습니다** — 이 러너도 만들지 않습니다.
- **가드 둘.** (1) 남은 창보다 예산이 크면 **시작하지 않습니다.** (2) 창이 닫힐 때
  살아 있으면 **프로세스 트리째 죽입니다.** (2)의 손실은 최대 1 fold이고, 죽은 fold는
  `fold_is_done`이 요구하는 OOF/test/report 3종이 없으므로 깨끗하게 "미완료"로 남아
  다음 밤에 다시 돕니다. 남은 체크포인트는 재실행이 덮어씁니다.
- **arm마다 pooled 패스로 끝납니다.** `ONLY_FOLDS`가 설정된 동안 `train_phase3.py`는
  pooled summary를 일부러 건너뛰므로(미실행 fold를 평균에 넣으면 조용히 축소됨),
  5 fold가 다 찬 뒤 `ONLY_FOLDS` 없이 한 번 더 돌려야 summary가 나옵니다. 학습 없음, 수 분.
- **긴 런 전에 `--job smoke`를 한 번.** 2 epoch을 버리는 디렉터리에 돌려
  `epochs`·`selected_on`·warm-start 경로를 첫 줄에서 확인합니다 — (b)의 10시간 사고가
  정확히 이 확인을 안 해서 났습니다.

**(d) Windows Modern Standby.** 프로세스가 죽지 않고 **그냥 느려집니다**
(실제 피해: 11시간 20분에 2 epoch). Kernel-Power event 506/507로 확인.

```powershell
powercfg /change standby-timeout-ac 0; powercfg /change hibernate-timeout-ac 0; powercfg /change monitor-timeout-ac 0
```

**(e) bit-exact 재현을 기대하지 마세요.** 파이프라인이 비결정적입니다(§5.14).
`set_seed`는 `np.random.seed` + `torch.manual_seed`만 설정하고
`torch.use_deterministic_algorithms`도 `cudnn.deterministic`도 설정하지 않습니다
(리포 전체에 해당 호출이 없습니다). **이번 라운드에는 일부러 켜지 않습니다** —
커널이 바뀌어 기존 15 run과의 비교 가능성이 사라지고, 일부 연산은 결정적 구현이
없어 에러가 납니다. 다음 라운드 설계 항목입니다.

---

## 5. 회의록 과제 — DeepMHCII 비교 + ablation

**이건 §9에 아직 없는 새 작업입니다.** 회의록: "deep mhc II랑 우리거 비교 TEST & ablation".
→ **DeepMHCII** (You et al., Bioinformatics 2022) · https://github.com/yourh/DeepMHCII

NetMHCIIpan-4.3 대신 이걸 쓰는 이유: NetMHCIIpan은 라이선스/서버 접근에서 막혀
있고(제출 입력 13,184쌍은 로컬 커밋 `dee01a4`에 완성돼 있으나 제출 불가),
DeepMHCII는 코드 공개 + 로컬 실행 가능 + **binding core 예측이 내장**(`--mode binding`)이라
우리 register 연구와 직접 맞붙습니다. **사전학습 가중치는 없습니다** — Releases가 비어
있고 README가 어떤 체크포인트도 링크하지 않아, 우리 split으로 직접 학습해야 합니다(§5.1).
라이선스는 비상업적 사용 무료, 상업적 사용은 저자 문의.

### 5.0a 실행 순서 — **DeepMHCII 먼저** (2026-12-22 결정)

1200 런(§4.1, 20.2 h)보다 **DeepMHCII를 먼저** 돌립니다. 근거: 핵심 비교가 1–2 h라
1200 일정에 거의 영향이 없고, 의존성이 전혀 없으며(우리 체크포인트도 1200 결과도
불필요), 회의록 과제를 먼저 닫을 수 있습니다. 반대로 1200을 먼저 걸면 20시간을
기다려야 시작합니다.

> **동시에 올리지 마세요.** 같은 4090을 씁니다. 2차 복제 때 epoch 시간이 5.56 s →
> 10.55 s로 계단처럼 꺾인 기록이 있어서(§5.14 부근), 겹쳐 돌리면 두 쪽 비용 추정이
> 모두 무의미해집니다.

| # | 단계 | 예상 | 상태 (2026-12-26) |
|---|---|---|---|
| 1a | `deepmhcii_make_input.py` | 수 분 | ✅ **완료** — 25,628 / 6,407 / fold `[5126,5126,5126,5125,5125]` 검증됨 |
| 1b | `threshold_sweep.py` | 5–15 분 | ✅ **완료 (2026-12-26)** — 비교표의 AUPRC 선택 칸과 4자리까지 일치. 선택 규칙 비대칭은 §5.0b |
| 2 | §5.0 clone + env | 30 분 | ✅ **완료** — torch 1.10.2가 4090에서 돕니다 (§5.0) |
| 3 | `binding.txt` 51행을 **실제 파일과 diff** | 수 분 | ✅ **완료** — `deepmhcii_binding_check.py`, 6개 항목 전부 일치 |
| 4 | `--mode` 생략 (train + eval) | **1.2 h** | **헤드라인은 이쪽** — 아래 주석. 6번이 이 체크포인트를 재사용 |
| 5 | `--mode binding` (B-1) | 수 분 | ✅ **완료** — 29/36. McNemar까지 2026-12-26 (`project_status.md` §5.16b) |
| 6 | `--mode 5cv` | **4.9 h** | 100 모델, 20 epoch × bs 128 (실측 57.1 ms/step). 보조 |
| 7 | B-2 allele swap | 수 분 (추론만) | ✅ **완료 (2026-12-26)** — 우리 0.065/0.201/0.223 vs 저쪽 **0.603** (§5.16c) |
| 8 | **그 다음** 1200 런 (§4.1) | 실측 **21.0 h**, 1회 연속 | ✅ **완료 (2026-12-24/25)** — §4.1a |

4–6번 합계 **약 6.2 h**라 야간 창(14 h) 하나에 여유 있게 들어갑니다.

> **순서가 5cv 먼저에서 뒤집혔습니다 (2026-12-23).** 의존성과 위험 둘 다 그 방향을
> 가리킵니다.
>
> - `--mode binding`은 `models/DeepMHCII-cartcell-<id>.pt`로 점수를 냅니다. 그 파일을
>   쓰는 건 train 패스뿐이고, 5cv가 쓰는 `-<id>-CV<k>.pt`로는 **대체되지 않습니다.**
> - 헤드라인이 train+eval로 옮겨졌으니(아래), 밤이 잘려도 잃는 쪽이 보조인 5cv가
>   됩니다.
>
> `--mode train`이 아니라 **`--mode`를 아예 생략**합니다. `main.py`의 `mode is None`
> 분기가 20개 모델을 학습하고 **같은 패스에서 test를 평가**해
> `results/DeepMHCII-cartcell.csv`를 씁니다. `--mode train`은 test를 아예 읽지 않아
> 뒤에 `--mode eval`이 한 번 더 필요합니다.

> **`-c/--continue`는 쓰지 않습니다.** `.pt`가 있으면 그 모델의 학습을 건너뛰는데,
> `models.py`는 검증 PCC가 처음 개선되는 epoch에 이미 저장합니다. 창이 닫혀 중간에
> 죽인 단계를 `-c`로 이어 붙이면 **절반만 학습된 앙상블 멤버를 조용히 채택**하게
> 됩니다. 죽은 단계는 p1200의 죽은 fold와 같이 처음부터 다시 돕니다.

> **`--mode binding`은 그냥 돌아가지 않습니다 (2026-12-23에 고쳤습니다).** 두 군데가
> 막혀 있었습니다.
>
> - `model_cnf['padding'] = model_cnf['binding']` — 우리 모델 yaml에 `binding` 블록이
>   없어 KeyError. 저쪽 값(40/3/34)을 그대로 넣었습니다.
> - `get_binding_data`가 모든 행의 allele을 `mhc_name_seq`에서 찾습니다. `binding.txt`
>   철자는 전부 `DRB1_0101` 꼴이라 우리 68개 어디에도 없어 **KeyError**. 그래서
>   `deepmhcii_binding_check.py --emit`이 allele을 우리 철자로 바꾸고 평가 가능한
>   **36행만** 남긴 `binding.cartcell.txt`를 씁니다 (12 allele). 라벨 core는 건드리지
>   않습니다 — 바뀌는 건 allele 열과 어느 행이 남는지뿐입니다.

> **생성 파일 이름에 전부 `.cartcell`이 붙습니다 (2026-12-23).** 예전 복사 지시는
> 우리 `data.txt` / `test_binary.txt` / `cv_id.txt`를 clone의 `data/`에 넣으라고
> 했는데, **clone에 정확히 그 이름의 파일들이 이미 있습니다** — 저자가 공개한
> IEDB2016 벤치마크입니다. 그대로 복사하면 기준선을 말없이 덮어쓰고, 저장소는
> 멀쩡해 보이는데 이후 모든 숫자의 출처가 사라집니다. 이름을 읽는 곳은 yaml뿐이라
> 비용은 없습니다. `git status`로 clone에 추가만 있고 수정이 없는지 확인했습니다.

> **5번 질문의 답 — 소스에서 확정했습니다 (더 이상 "판정 불가"가 아닙니다).**
> `main.py`의 `train()`은 `valid_data`가 없으면
> `train_test_split(test_size=data_cnf.get('valid', 1000), random_state=1240)`으로
> **1,000행을 떼어 냅니다.** 우리 `data_cartcell.yaml`에 `valid` 키가 없으므로
> (생성기가 일부러 뺐고 상류 `data.yaml`에도 없습니다) 이 폴백이 작동합니다.
> 그런데 **`--mode 5cv`도 `valid_data`를 넘기지 않습니다** —
> `train(model, data_cnf, model_cnf, train_data=train_data)`로만 부릅니다. 따라서:
>
> - **5cv에서 선택에 쓰이는 1,000행은 학습 부분(4/5)에서 떼어 낸 것이고, 평가되는
>   fold가 아닙니다.** 즉 저쪽 5cv 예측은 **선택에 오염되지 않았습니다.**
> - **우리 OOF는 오염돼 있습니다.** `train_phase3.py`의 `train_one_fold`는 `va_idx`의
>   AUPRC로 체크포인트를 고른 **바로 그 `va_idx`에 대해** OOF를 씁니다. 600 draw 중
>   최대를 그 행들에서 고른 것이니 위로 편향됩니다.
> - 🚨 **그래서 `--mode 5cv` ↔ 우리 OOF 비교는 우리에게 유리한 쪽으로 기울어
>   있습니다.** §5.3이 잡은 선택 *지표* 비대칭(PCC vs AUPRC) 위에 선택 *데이터*
>   비대칭이 하나 더 쌓입니다. **test(6,407행)는 양쪽 다 깨끗하므로 헤드라인 비교는
>   `--mode 5cv`가 아니라 기본 모드(train + eval on test)** 로 가야 합니다. 5cv는
>   보조로 남기고, 쓸 때 이 비대칭을 각주에 적으세요. 앙상블 크기도 다릅니다
>   (우리 5-fold 평균 vs 저쪽 20모델 평균).
> - 20개 앙상블 모델이 `random_state=1240`을 **공유**하므로 한 fold 안에서 전부 같은
>   1,000행을 씁니다. 다양성은 init과 shuffle에서만 옵니다.

### 5.0b 결과 — 2026-12-23 밤, 4–6단계 전부 완료

20:00–22:06, 세 단계 모두 rc 0. `--job deepmhcii`가 창 안에서 처리했고, 죽은 단계는
없습니다. 진짜 학습인지 먼저 확인했습니다: torch **1.10.2+cu113 / RTX 4090**, epoch
로그 **400줄**(20 모델 × 20 epoch), 193 step/epoch, train loss 0.0656 → 0.0187,
검증 PCC 0.498 → 0.735.

> **⏱ 예산 추정이 2.9배 빗나갔습니다 (우리 쪽 오차, 기록해 둡니다).**
>
> | | 추정 | 실제 |
> |---|---|---|
> | train+eval | 1.2 h | **0.43 h** |
> | `--mode binding` | 수 분 | 0.01 h |
> | `--mode 5cv` | 4.9 h | **1.68 h** |
> | 합계 | 6.2 h | **2.11 h** |
>
> 출처는 `deepmhcii_env_probe.py`의 **57.1 ms/step**입니다. 실제 학습 루프는
> **약 16.7 ms/step**(tqdm 60 it/s)이었습니다. step 수(306,000 / 77,200)는 맞았으니
> 틀린 건 step당 비용 하나입니다. 가장 그럴듯한 원인: sm_89 네이티브 커널이 없어
> **PTX JIT**가 걸리는데, 프로브가 잰 구간이 **30 step뿐**이라 그 1회 비용이 분산되지
> 않고 전부 평균에 들어갔습니다. 실제 런은 77,200 step에 나눠 흡수합니다.
> **교훈: 짧은 마이크로벤치는 JIT가 걸리는 arch에서 상한조차 못 됩니다.** 다만 이
> 오차는 안전한 방향이었고(예산 과대 → 창 안에 넉넉히), 가드가 아니라 추정만
> 바꿉니다. §5.2 표는 실측으로 갈음하세요.

**B-1 (core 예측): DeepMHCII 36행 중 29행 정답 (80.6%), 우리는 9 / 9 / 7.**
✅ **2026-12-26 완료 — 결과는 `project_status.md` §5.16(b).** McNemar 전부
p < 1e-4이지만, **unseen 19행만 보면 p = 0.039–0.109로 판정 불가**입니다. 저쪽의
train 15행 15/15가 pooled p를 끌고 갑니다.

> **per-row picks는 다시 뽑을 필요가 없었습니다.** `main.py`의 binding 분기가
> `print(pdb, mhc_name, peptide, core, core_, core == core_)`로 **행별로 이미
> 찍고 있었고**, 그 36줄이 `logs/night_deepmhcii_deepmhcii_binding.log`에
> 남아 있습니다. 거기서 뽑으면 clone을 건드리지 않아도 되고(다운로드 코드는
> 체크아웃 그대로 둡니다), **29/36을 낸 바로 그 실행의 pick**이라 재실행 편차가
> 끼어들 여지도 없습니다. 추출본은 `reports_deepmhcii_cores.tsv`이고, True 개수가
> 29인 것·모든 pick이 해당 peptide의 부분문자열인 것·pdb가 유일한 것을 확인했습니다.

**🚨 헤드라인 (test 6,407행, 양쪽 모두 선택 오염 없음).** `deepmhcii_compare.py`가
같은 행에 두 정의를 모두 적용합니다. 우리 점수는 `reg_yhat` — 같은 affinity 척도의
회귀 출력이라 like-for-like입니다 (`cls_prob`는 8.71 nM에서 학습돼 500 nM 랭킹에서
포화합니다: pooled AUC 0.69, 훨씬 나쁩니다).

| 500 nM 기준 | macro AUC | macro PCC | pooled AUC | pooled AUPRC | pooled PCC |
|---|---|---|---|---|---|
| phase3 (CapsNet) | 0.8557 | 0.6924 | 0.8707 | 0.7937 | 0.7487 |
| no-routing | 0.8472 | 0.6869 | 0.8674 | 0.7914 | 0.7474 |
| phase2 | 0.8383 | 0.6548 | 0.8538 | 0.7670 | 0.7111 |
| **DeepMHCII** | **0.8971** | **0.7733** | **0.9085** | **0.8535** | **0.8010** |

**DeepMHCII가 모든 지표에서, 두 cutoff 모두에서 우리 세 arm을 앞섭니다.** 8.71 nM
기준에서도 같습니다 (pooled AUC 0.9354 vs 우리 최고 0.8945). macro AUC 0.8971이
저쪽 자체 csv와 소수점 7자리까지 일치하므로 행 정렬도 독립적으로 확인된 셈입니다.

> ✅ **분류 칸을 `threshold_sweep.py`로 다시 계산했습니다 (2026-12-26).** 위 표의
> AUPRC 선택 칸과 **소수점 4자리까지 일치**합니다 — 서로 다른 두 스크립트가
> 독립적으로 같은 수를 냈으니 이 칸은 확정으로 봐도 됩니다.
>
> 그런데 sweep은 위 표가 **보여주지 않는 것**을 하나 보여줍니다. 위 표는 AUPRC 선택
> 한 규칙만 담고 있는데, `reg_yhat` × 500 nM에서 **우리 세 arm의 순위가 선택 규칙에서
> 뒤집힙니다**:
>
> | 규칙 | phase2 | phase3 | no-routing | phase3 − phase2 |
> |---|---|---|---|---|
> | AUPRC (주 기준) | 0.8538 | **0.8707** | 0.8674 | **+0.0169** (p=.001) |
> | composite | **0.8828** | 0.8744 | 0.8646 | **−0.0084** (p=.001) |
> | r 최대 | **0.8856** | 0.8790 | 0.8725 | **−0.0066** (p=.001) |
>
> **DeepMHCII와의 격차 0.038은 이 세 규칙이 만드는 폭 0.032보다 겨우 큽니다.**
> §5.3이 경고한 선택 규칙 비대칭이 500 nM에서도 그대로입니다 — 비교를 인용할 때
> **규칙을 같이 적지 않으면 그 숫자는 의미가 없습니다.**
>
> `cls_prob`를 500 nM 랭킹에 쓰면 pooled AUC 0.69입니다. 8.71 nM에서 학습된 head라
> 당연하고, **비교표에 넣으면 안 되는 칸**입니다. 반대로 8.71 nM에서는 `reg_yhat`
> pooled AUC가 **phase2 0.9045로 우리 중 1위**(phase3 0.8927, no-routing 0.8945)라,
> capsule이 보태는 양은 어느 cutoff에서도 검출되지 않습니다.

> **같이 읽어야 할 것 둘.**
>
> - **앙상블 크기 교란 — 확인했고, 대부분 기각됩니다.** 저쪽은 20모델, 우리는
>   5-fold입니다. 이미 학습된 모델 0–4를 `--mode eval -n 5`로 다시 평가해(학습 없음,
>   수 초) 5개로 맞춰 봤습니다: pooled AUC **0.9017**. 20모델 0.9085에서 **0.0068**만
>   떨어집니다. 즉 격차 0.0378 중 앙상블 몫은 약 **18%**이고, **크기를 맞춰도 0.031이
>   남습니다.** (`results/ens05_DeepMHCII-cartcell.npy`에 보관. `--mode eval`이
>   `results/DeepMHCII-cartcell.npy`를 덮어쓰므로 20모델 원본은 `results/ens20/`에
>   백업해 두고 되돌려 놨습니다.)
> - **routing의 이득이 격차보다 훨씬 작습니다.** phase3 − no-routing = pooled AUC
>   **0.0033**인데, DeepMHCII − phase3 = **0.0378**입니다. 열 배 차이입니다. ablation의
>   결론이 "routing이 조금 돕는다"라 해도, 그 조금이 방법 선택 앞에서 갖는 무게는
>   이 비율로 읽어야 합니다.

### 5.0 환경 — 이 저장소에 없는 유일한 것

`deepmhcii_make_input.py`와 `threshold_sweep.py`는 커밋돼 있지만, **DeepMHCII 저장소
자체와 그 실행 환경은 여기 없습니다.** 그 기계에서 한 번 해야 합니다.

> ### ✅ 2026-12-23: 끝났습니다 — torch 1.10.2가 4090에서 **돕니다**
>
> 가장 컸던 일정 리스크였습니다. `requirements.txt`가 **torch==1.10.2 / python 3.9.7**로
> 2022년 고정이고 4090은 **sm_89**라, 커널이 없어 아예 안 뜰 가능성을 의심했습니다.
> **실측으로 기각했습니다.** 아래가 실제로 만든 환경입니다.
>
> ```bash
> # conda 없음. uv가 파이썬까지 받아 줍니다.
> mkdir -p ~/Desktop/공부/DeepMHCII_clone && cd ~/Desktop/공부/DeepMHCII_clone
> git clone --depth 1 https://github.com/yourh/DeepMHCII.git
> uv venv --python 3.9 .venv39
> uv pip install --python .venv39 "torch==1.10.2" \
>   --index-url https://download.pytorch.org/whl/cu113
> uv pip install --python .venv39 "setuptools<81"      # 아래 함정
> uv pip install --python .venv39 -r DeepMHCII/requirements.txt
> ```
>
> - **`setuptools<81`을 꼭 먼저.** torch 1.10.2가 `pkg_resources`를 import하는데 uv
>   venv에는 setuptools가 없고, setuptools 81+는 `pkg_resources`를 **뺐습니다.**
>   안 깔면 `import torch`부터 `ModuleNotFoundError`입니다.
> - **저장소 바깥, 전용 디렉터리에 clone하세요.** 우리 env는 torch 2.6.0+cu124이고
>   저쪽은 1.10.2입니다. 리포 안에 두면 중첩 git 저장소가 되어 커밋이 지저분해집니다.
> - **검증은 `deepmhcii_env_probe.py`로.** import만 보면 안 됩니다 — `IConv`가
>   `groups=batch_size`짜리 grouped conv1d라 cuDNN 경로이고, cuDNN에는 PTX 폴백이
>   없습니다. 프로브는 그 연산 자체와 실제 네트워크 forward/backward까지 돌립니다.
>
> ```bash
> cd <clone 부모>
> .venv39/Scripts/python.exe \
>   <repo>/codes/custom_codes/deepmhcii_env_probe.py --repo <clone>/DeepMHCII
> ```
>
> **arch list는 판정 근거가 못 됩니다.** 1.10.2는 `sm_37..sm_86 + compute_37`을 싣고
> 돌고, 2.6.0은 **PTX를 하나도 안 싣고도** 돕니다. 둘 다 `sm_89` 네이티브가 없는데
> 둘 다 실행됩니다. **연산을 직접 돌려 보는 것 말고는 답이 없습니다.**

```bash
git clone https://github.com/yourh/DeepMHCII.git
cd DeepMHCII && cat requirements.txt     # 먼저 읽고 버전을 확인하세요
```

- **우리 환경과 분리하세요.** 저쪽은 2022년 코드(PyTorch 1.x 계열)이고 우리는 2.7+
  입니다. 같은 env에 올리면 둘 중 하나가 깨집니다 — conda env나 venv를 따로 파세요.
- **`.cuda()`가 하드코딩**이라 CPU로는 안 돕니다(§5.1). 반드시 GPU 있는 쪽에서.
- `data/binding.txt`, `data/pseudosequence.2016.all.X.dat` 등 **저쪽 데이터는 clone에
  딸려 옵니다.** 우리가 덮어쓸 건 `data.txt` / `test_binary.txt` / `cv_id.txt` /
  pseudo 파일 4개뿐이고, `binding.txt`는 **저쪽 것을 그대로 씁니다**(§5.5).

### 5.1 실제 사양 (저장소 소스 확인, 2026-12-22)

`configure/deepmhcii.yaml` · `main.py` · `deepmhcii/{networks,models,data_utils}.py`를
직접 읽고 확인한 값입니다.

| 항목 | 값 |
|---|---|
| 학습 설정 | `batch_size: 128`, `num_epochs: 20`, **Adadelta lr 0.9**, weight_decay 1e-4 |
| 손실 | **MSELoss + sigmoid 출력** — 분류 헤드가 **없습니다** (회귀 전용) |
| 체크포인트 선택 | **val PCC가 개선될 때만 저장** (`best` 초기값 0.0), early stopping 없음 |
| 모델 크기 | emb 16×2, `IConv` 4분기 (kernel 9/11/13/15 × 채널 256/128/64/64), linear 512→256→128→1. 확인된 파라미터 166,817 + IConv 4개 ≈ **35만 안팎** (우리 23.5만–26.9만과 같은 자릿수) |
| **앙상블** | `-n/--num_models` **기본 20** — 독립 모델 20개를 학습해 평균 |
| 하드웨어 | `.cuda()`가 **하드코딩** — CUDA 필수, CPU 실행 불가 |
| 사전학습 가중치 | **없습니다.** Releases 비어 있고 README가 어떤 체크포인트도 링크하지 않음 → 직접 학습 |

입력 형식 (`data_utils.py`):

```
data.txt / test_binary.txt :  peptide_seq  score  mhc_name      (공백 구분, 3필드)
pseudosequence...dat       :  mhc_name  mhc_seq                 (2필드)
cv_id.txt                  :  학습 행마다 fold 정수 1개 (행 수 일치 assert)
binding.txt                :  pdb  mhc_name  mhc_seq  peptide_seq  core   (core는 9-mer assert)
```

`len(peptide) < 9`인 행은 버립니다. 최대 길이 제한은 없고 padding은
`peptide_len: 21`(학습) / `40`(binding)에 맞춰 `MHCIIDataset`이 처리합니다.
`ACIDS = '0-ACDEFGHIKLMNPQRSTVWY'` — **22토큰**(2026-12-23 정정, 21이 아님):
index 0이 padding, **index 1이 `'-'` = gap/unknown**, 그 뒤 아미노산 20종.
`datasets.py`가 `ACIDS.index(x if x in ACIDS else '-')`로 인코딩하므로 **모르는 문자는
전부 `'-'`로 갑니다.** 이게 `pseudosequence.2016.all.X.dat`의 `X`가 터지지 않는 이유이고,
**우리 pseudo CSV의 `X`도 같은 버킷으로 갑니다** — 우리 `blosum_encode`는 X를 0 열 +
mask 0으로 죽이는데 저쪽은 **학습되는 gap 임베딩**을 줍니다. 비대칭이지만 치명적이진
않고, 표 각주에 적으면 됩니다. 우리 peptide에는 X가 0개라 peptide 쪽은 무관합니다.

### 5.2 소요 시간 추정 — 우리 데이터 기준

**2026-12-23: 추정이 실측으로 바뀌었고, 숫자가 올라갔습니다.** 이전 판은 우리 Phase2
실측에서 올려 잡은 10–25 ms/step을 썼는데, **고정된 torch 1.10.2에서는 57.1 ms/step**
입니다. 그 10–25 범위는 **최신 torch 기준으로는 맞았습니다** — 2.6.0이 20.3 ms/step.

| 모드 | 학습 모델 수 | 총 step | **torch 1.10.2 (고정)** | torch 2.6.0 |
|---|---|---|---|---|
| `--mode 5cv` | 20 × 5 fold = **100개** | 306,000 | **4.9 h** | 1.7 h |
| 기본 (train/eval) | **20개** | 77,200 | **1.2 h** | 0.4 h |
| `--mode binding` | **0개** (train 체크포인트 재사용) | — | 수 분 | 수 분 |
| `--mode lomo` | 20 × 약 45 group × 5 = **4,500개** | 2,034만 | **약 320 h — 돌리지 마세요** | 115 h |

step 수를 322,000에서 **306,000으로 정정**했습니다: 5cv의 각 fold에서 `train()`이
4/5(20,502행)를 받은 뒤 **selection용으로 1,000행을 또 떼므로** 실제 학습은 19,502행,
bs=128에서 153 step/epoch입니다. 기본 모드도 25,628 − 1,000 = 24,628행 → 193 step.

**1.10.2를 권합니다.** 핵심 비교 전체(5cv 4.9 h + train 1.2 h + binding 수 분)가
**약 6.2 h**라 야간 창(14 h) 하나에 여유 있게 들어갑니다. 즉 **충실도가 공짜입니다** —
"저자 코드를 공개된 그대로 돌렸다"가 조건 없이 성립하는 쪽을 버릴 이유가 없습니다.
2.6.0으로 바꾸면 2.8배 빠르지만 TF32 기본값까지 달라지고(1.10은 matmul TF32 on,
1.12+는 off), 어차피 **양쪽 다 우리 split으로 처음부터 학습**하므로 재현할 공개 수치가
없어 속도 말고 얻는 게 없습니다. 파라미터 수는 두 버전에서 354,497로 동일합니다.

> 위 시간은 **연산만**입니다 — DataLoader도, epoch마다 도는 valid 패스도 빠져 있어
> 실제 런은 조금 더 걸립니다.

**LOMO만 비현실적입니다.** 필요하면 `-n 3`으로 앙상블을 줄여 약 13 h이지만,
그건 저쪽 방법을 바꾸는 것이므로 **비교 표에는 쓸 수 없습니다**(별도 보조 분석으로만).

> **즉 핵심 비교(`--mode 5cv`)는 1–2시간짜리입니다.** 우리 1200 런 20.2시간과
> 비교하면 사실상 공짜고, **4.1보다 먼저 돌려도 전체 일정에 거의 영향이 없습니다.**

### 5.3 ⚠️ 이 비교의 가장 큰 함정 — 선택 규칙

**DeepMHCII는 val PCC가 개선될 때만 체크포인트를 저장합니다.** 즉 저쪽은
**회귀 지표로 선택한 모델**입니다 — 우리 분류로 치면 **`r 최대` 규칙**에 해당합니다.

그런데 우리 헤드라인 표는 **AUPRC 선택**입니다. 이 둘을 그냥 맞대면
**이 프로젝트가 비판하는 바로 그 비교**가 됩니다 — §5.10에서 측정했듯 선택 규칙이
회귀 우위의 **부호를 뒤집고 두 방향 모두 p=.001**입니다.

**따라서 비교 표에는 우리 쪽 세 규칙(AUPRC / 복합 / r 최대)을 전부 넣고, 저쪽이
r 최대 계열이라는 것을 명시해야 합니다.** 한 칸만 뽑아 쓰면 안 됩니다.

그리고 **DeepMHCII에는 분류 헤드가 없습니다**(sigmoid + MSE). AUROC·AUPRC를 재려면
회귀 출력을 임계값으로 자르는 수밖에 없고, 그 사실을 표 각주에 적어야 합니다.
우리 Phase2의 분류 우위(6/6 칸)를 저쪽과 비교할 때 특히 중요합니다.

### 5.4 입력 변환 — 스크립트가 있습니다

`codes/custom_codes/deepmhcii_make_input.py` 가 우리 데이터를 저쪽 형식으로 바꾸고
**쓴 결과를 저쪽 파서와 같은 규칙으로 재검증**합니다(필드 수, score 범위, allele
커버리지, cv_id 행 수, fold 일치).

```bash
cd codes/custom_codes
python -I deepmhcii_make_input.py          # deepmhcii_input/ 생성 + 자체 검증
python -I deepmhcii_make_input.py --verify # 나중에 재확인만
```

출력(`deepmhcii_input/`, **gitignore** — 커밋된 입력에서 결정적으로 재생성됨):

| 파일 | 내용 |
|---|---|
| `data.txt` | 25,628행 `peptide score mhc_name` |
| `test_binary.txt` | 6,407행 |
| `cv_id.txt` | 25,628행, fold 크기 `[5126, 5126, 5126, 5125, 5125]` |
| `pseudosequence.cartcell.dat` | 68 allele `mhc_name mhc_seq` |
| `data_cartcell.yaml` · `deepmhcii_cartcell.yaml` | 바로 쓰는 config |

GPU 기계에서:

```bash
cp deepmhcii_input/{data.txt,test_binary.txt,cv_id.txt,pseudosequence.cartcell.dat} <DeepMHCII>/data/
cp deepmhcii_input/{data_cartcell.yaml,deepmhcii_cartcell.yaml} <DeepMHCII>/configure/
cd <DeepMHCII>
python main.py -d configure/data_cartcell.yaml -m configure/deepmhcii_cartcell.yaml --mode 5cv
```

검증된 사실:

- **행 순서가 중요합니다.** `get_data`는 파일 순서로 읽고 cv_id도 파일 순서로 읽으므로,
  스크립트는 `train_data.txt`와 **같은 순서**로 쓰고 정렬·셔플을 하지 않습니다.
- **fold는 학습 코드와 같은 객체에서 뽑습니다** — `KFold(5, shuffle=True,
  random_state=42).split(np.arange(n))` (`train_phase2.py:220`). `cv_id[i] = k`는
  행 i가 fold k의 **validation**에 들어간다는 뜻이고, 이게 `main.py`의 5cv가 읽는 방식입니다.
  즉 **DeepMHCII fold 2와 Phase2 fold 2가 같은 행을 뺍니다.**
- **score는 bit-identical**로 확인했습니다(`np.array_equal`, max abs diff 0.0).
  우리 `affinity`가 이미 `1 − log(IC50)/log(50000)`로 [0,1]이라 저쪽 sigmoid+MSE에 그대로 맞습니다.
- **`peptide_len`을 21 → 25로 올렸고, 25가 안전한 것을 소스로 확인했습니다.**
  `datasets.py`가 `[:peptide_len]`로 **C-말단부터 조용히 자릅니다**(assert도 경고도
  없음) — 21로 두면 train 157행 / test 44행이 잘립니다. 우리 최대 길이가 정확히
  25이므로 25에서는 **0행이 잘립니다**(확인함).
  네 분기 전부 `off + cs = 15`(3+9, 2+11, 1+13, 0+15)라 conv 출력 폭이
  **L − 8로 동일**하고(21→13, 25→17), 마스크도 `masks[:, None, -conv_out.shape[2]:]`라
  어떤 L ≥ 9에서도 맞습니다. `IConv`는 `(out_channels, kernel_size, mhc_len)`로만
  크기가 정해져 **peptide 길이와 무관**합니다. 즉 코드 변경 없이 돕니다.
  나머지 하이퍼파라미터는 전부 저쪽 값 그대로 — **padding 폭은 데이터의 성질이지
  방법이 아닙니다**(저쪽 binding 모드도 이미 40을 씁니다).
- **모델 크기 확정: 354,497 파라미터** (IConv 187,648 + 나머지 166,849) — 실제로
  빌드해 센 값입니다(torch 1.10.2와 2.6.0 양쪽에서 동일). **이전에 적힌 354,465는
  ACIDS를 21토큰으로 세서 난 오차**이고, 차이 32는 16폭 임베딩 2개의 행 하나씩입니다.
  우리 Phase2 235,492 / Phase3 269,235과 같은 자릿수입니다.
- `len(peptide) < 9`인 행은 우리 데이터에 **0개**라, `get_data`가 아무것도 버리지 않아
  cv_id 행 수 assert가 성립합니다. 비표준 잔기도 0개.

> **`--mode binding`을 쓰려면 config에 `binding` 키를 더하세요.** 생성된 config에는
> 일부러 빼뒀는데, **그 데이터는 저장소에 들어 있습니다**(`data/binding.txt`, 51행).
> 우리가 만들 필요가 없습니다 — 설계는 §5.5.

### 5.5 core 예측 비교 — 설계 (확정)

**전제가 바뀌었습니다: `binding.txt`를 우리가 만들 필요가 없습니다.** DeepMHCII
저장소가 `data/binding.txt`(3,972 B, **51행**, 18 allele)를 동봉합니다. PDB 구조에서
온 라벨이고(1열이 `2FSE`, `1J8H` 같은 PDB ID), 형식은 공백 구분 5필드
`PDB  allele  pseudoseq  peptide  core`이며 `get_binding_data`가
`assert len(core) == 9`로 모든 행을 검사합니다.

> 51행은 제가 직접 내려받은 게 아니라 fetch 결과를 옮겨 적은 것입니다. **그 기계에서
> clone 한 뒤 실제 파일과 대조(diff)한 다음 쓰세요.** 아래 숫자는 그 전사본 기준입니다.

#### 우리 모델로 평가 가능한 행: 51 중 **36**

| 탈락 사유 | 행 수 | 비고 |
|---|---|---|
| 마우스 allele (`H-2-IAb`, `H-2-IAd`) | 4 | pseudo-seq 없음. 복구 불가 |
| 우리 68 allele에 없음 | 3 | `DQA1*05:05-DQB1*02:01` 2, `DQA1*03:03-DQB1*03:02` 1 |
| peptide 길이 < 13 (우리 학습 범위 밖) | 6 | 11–12 aa |
| peptide에 `X` | 2 | 1행은 길이로도 탈락, 실질 1행 |
| **평가 가능** | **36** | |

**allele 이름 변환 규칙** (예시가 아니라 규칙입니다, 그 기계에서 그대로 재현하세요):

| 저쪽 형식 | 처리 | 우리 형식 |
|---|---|---|
| `DRB{n}_{xx}{yy}` | `DRB{n}*{xx}:{yy}` | `DRB1_0101` → `DRB1*01:01` |
| `HLA-{...}-{...}` | `HLA-` 떼고 `-`로 쪼갠 뒤 각 토막에 `([A-Z]+\d)(\d\d)(\d\d)` → `\1*\2:\3`, 다시 `-`로 결합 | `HLA-DQA10303-DQB10302` → `DQA1*03:03-DQB1*03:02` |
| `H-2-*` | 대응 없음 (마우스) | — |

36행 전부 우리 pseudo CSV에 있고, 우리 `blosum_encode`는 `X`를 **전부 0 열 + mask 0**으로
처리하므로(=padding과 동일) 터지지 않습니다. 길이 25 초과 행은 0개라 잘림도 없습니다.

**탈락한 15행의 PDB ID** — 그 기계에서 세어 36이 안 나오면 여기와 대조하세요:

| 사유 | PDB ID |
|---|---|
| 마우스 | `1MUJ` `4P23` `1IAO` `2IAD` |
| allele 없음 | `1JK8` `1S9V` `4OZG` |
| 길이 < 13 | `2Q6W` `4H26` `2SEB` `4I5B` `4P4K` `3WEX` |
| `X` 포함 | `2IPK` `1PYW` |

사유가 겹치는 행이 있습니다(`1S9V`는 11 aa이자 allele 없음, `1IAO`는 12 aa이자 마우스,
`1PYW`는 11 aa이자 `X`). 위 15개는 **중복 없는 합집합**이고 51 − 15 = 36입니다.

#### 🚨 이 데이터셋은 allele 조건화를 검정할 수 없습니다

**전수 확인했습니다. core가 allele에 따라 달라지는 peptide가 51행 중 0개입니다.**
두 개 이상의 allele과 함께 나오는 peptide가 3개 있는데(`PKYVKQNTLKLAT` 2개,
`PVSKMRMATPLLMQA` 3개, `SAVRLRSSVPGVR` 3개), **셋 다 allele이 달라도 라벨 core가
동일합니다.**

이게 설계를 둘로 쪼갭니다. 이 사실을 모르고 §5.3의 "진짜 질문"을 `--mode binding`
하나로 답하려 하면, **정답이 allele에 의존하지 않는 데이터로 allele 의존성을
재려는** 셈이 됩니다. allele-blind 모델이 이 셋에서는 **어디서도 손해를 보지
않습니다.**

#### 작업 B-1 — `binding.txt` (외부 라벨, 36행): "core를 찾긴 하는가"

비교 대상 4개: Phase2 / Phase3 / no-routing / DeepMHCII. 같은 36행.

측정:

| 지표 | 정의 |
|---|---|
| **exact match** | 예측 9-mer 문자열 == 라벨 9-mer (DeepMHCII가 하는 것) |
| **offset error** | \|예측 시작 위치 − 라벨 시작 위치\|. 근소한 빗나감이 보임 |
| **chance A / B** | `core_baseline.py`의 열거 기준 그대로. 36행에서는 더더욱 필수 |

통계는 **McNemar(paired)** — 네 모델이 같은 36행을 보므로 독립 비율 두 개를 비교하면
안 됩니다. n=36에서 paired는 unpaired보다 훨씬 셉니다.

**검정력을 먼저 적어두세요.** n=36이면 비율의 95% CI가 대략 **±16 %p**입니다. 즉 이
비교는 **큰 차이만** 잡습니다. "allele 조건화가 필수"라는 주장을 *기각*하는 데는
쓸 수 있어도, 작은 우위를 *입증*하는 데는 못 씁니다. 36행 중 DRB1이 다수라
per-allele 분해는 무의미하니 pooled만 보고하고 그 사실을 밝히세요.

**노출(exposure)로 쪼개세요 — 공짜인데 정보가 많습니다.** 36행의 (allele, peptide)
쌍 중 **15개가 우리 train split에, 2개가 test split에** 있습니다 —
train: `1J8H` `1FYT` `1SJH` `3PGD` `3PDO` `1AQD` `1KLG` `3C5J` `4OV5` `4IS6` `1T5X`
`1BX2` `1HQR` `4MCY` `1FV1` / test: `1SJE` `4MDI` / 나머지 19행은 미노출. core 라벨은
**양쪽 모델 누구도 학습하지 않습니다**(우리는 core 라벨이 아예 없고, 저쪽도 binding
모드에서 학습을 안 합니다) — 즉 정답이 샌 건 아닙니다. 하지만 그 쌍의 *affinity*는
학습했으므로, seen(15) vs unseen(21)에서 정확도가 크게 다르면 "affinity를 맞춘 것이
core 위치를 간접적으로 날카롭게 한다"는 얘기가 됩니다. **DeepMHCII도 우리 split으로
학습하니 노출이 동일**해서, 이 쪼개기가 양쪽에 똑같이 적용됩니다.

#### B-1 실행 — `core_binding_eval.py`

```bash
cd codes/custom_codes
python -I core_binding_eval.py --binding ../../../DeepMHCII/data/binding.txt
```

```bash
# 저쪽 per-row picks를 받은 뒤 (pdb <TAB> core), 짝지어 McNemar까지
python -I core_binding_eval.py --binding ../../../DeepMHCII/data/binding.txt \
  --their-cores deepmhcii_cores.tsv
```

**core 정의는 §4의 3.13–3.23× 수치와 같은 규칙을 씁니다** — fold 체크포인트에 걸쳐
**평균낸** `pos_prob`의 argmax, tensor 좌표. `register_shift.predict_variants`가 쓰는
것과 같습니다. 여기서 정의를 새로 만들면 그 표와 비교가 불가능해집니다. 일반 peptide는
shift도 flank도 없으므로 tensor 위치가 곧 peptide 상대 위치이고, 9-mer는
`peptide[t:t+9]`입니다. 모델이 peptide 끝을 넘겨 가리키면(§4에서 300 중 27건)
**버리지 않고 오답으로 셉니다.**

- **일치는 9-mer 문자열로 판정합니다**(인덱스 아님). 한 peptide 안에서 9-mer가 반복될
  수 있기 때문이고, 이게 chance를 `1/n`이 아니라 **열거**로 구하는 이유이기도 합니다.
  A = t ∈ 0..16 균일, B = r ∈ 0..L−9 균일 — `core_baseline.py`와 같은 A/B입니다.
- **offset error는 라벨의 가장 가까운 출현까지의 거리**입니다. 라벨이 peptide에 없으면
  `None`이고 chance 0으로 처리하며, 그런 행이 있으면 경고로 찍습니다.
- 행 필터와 allele 매핑은 **`deepmhcii_binding_check.py`에서 import** 합니다
  (`classify()`로 추출해 공유). 사본을 만들면 36이라는 수가 두 가지 뜻을 갖게 됩니다.

여기서 확인한 값 — 평가 가능 36행, 노출 **train 15 / test 2 / unseen 19**(검증된
체크와 일치), **평균 chance A 0.0588, B 0.1515**. A가 정확히 1/17이라는 건 36행에서
라벨 9-mer가 각 peptide 안에 한 번씩만 나온다는 뜻입니다.

> **검정력을 결과보다 먼저 읽으세요.** n=36에서 비율의 95% CI는 약 **±16 %p**.
> DeepMHCII의 29/36과 우리 숫자의 차이가 McNemar에서 유의하지 않게 나오는 쪽이
> 기본값이라고 보는 게 맞습니다. 51행 중 27행이 DRB1이라 per-allele 분해는 하지 않고
> pooled만 냅니다.

#### 작업 B-2 — allele swap (라벨 불필요): "allele 조건화가 실제로 쓰이는가"

B-1이 못 하는 질문이 여기 있고, 이게 논문에서 새로운 쪽입니다.

같은 peptide를 **여러 allele과 짝지어 core 예측이 움직이는지** 봅니다.

> **[정정] 2026-12-26 — 위 문단이 원래 "우리 쪽은 측정이 아니라 증명이고 이동률은
> 정확히 0%"라고 적혀 있었습니다. 틀렸습니다.** 제가 `ablate_pseudo.py`의 docstring을
> 근거로 썼는데, 그 docstring도 `core_conditioning` 도입 **이전**의 구조를 설명합니다.
> `models/common.py`의 현재 `CoreRegister.forward`는
>
> ```python
> score = self.score_conv(x).squeeze(1)
> if self.mhc_proj is not None:
>     cos = (F.normalize(feat, dim=1) * m.unsqueeze(2)).sum(dim=1)
>     score = score + self.cond_gate * cos
> pos_prob = F.softmax(score, dim=1)
> ```
>
> 즉 allele이 **softmax 이전에** score로 들어가므로 **core 선택 자체에 들어갑니다.**
> `CoreRegister`의 에러 메시지도 그렇게 적혀 있습니다 — *"the caller must encode the
> allele before selecting the core, not after."* 그리고 **gpu600 세 config 전부
> `core_conditioning: true`** 입니다. 따라서 **우리 쪽 이동률도 실측 대상**이고,
> 0이 보장되는 건 `mhc_dim=None`으로 지은 arm(= `cond_gate` 자체가 없는 것)뿐입니다.
> 스크립트는 `allele_swap_core.py`, 정정 경위는 그 docstring에 있습니다.

- **우리 쪽도 측정입니다.** `cond_gate`(학습된 스칼라, fold별로 출력됨)가 pocket이
  register를 얼마나 움직이게 할지를 정합니다. 이동률과 gate를 같이 읽으세요 — gate가
  유의미한데 이동률이 0에 가까우면 gate가 아닌 다른 것이 효과를 뭉개고 있다는 뜻입니다.
- **DeepMHCII 쪽이 실제 측정 대상입니다.** `IConv`가 MHC 임베딩에서 **표본마다 커널을
  생성**하므로 core 선택이 allele에 의존할 수 **있습니다**. 문제는 *할 수 있다*와
  *한다*가 다르다는 것 — 이 프로젝트는 이미 dynamic routing에서 같은 걸 겪었습니다
  (coupling의 88~91%가 입력 무관 고정 패턴, 제거해도 p=0.373).
- **그래서 이 실험의 값어치는 결과가 어느 쪽이든 있습니다.** 이동률이 크면 "allele
  조건화가 실제로 작동하고, 우리 구조가 못 하는 일을 한다"는 저쪽의 우위입니다.
  **0에 가까우면, 저쪽의 interaction layer도 실질적으로 allele-blind**라는 뜻이고,
  이건 §6 routing null과 같은 형태의 음성 결과로 쓸 수 있습니다.
- 라벨이 필요 없으므로 **36행이 아니라 우리 test 6,407행 전체**에서 돌릴 수 있습니다.
  검정력 문제가 사라집니다.

교란 축은 `ablate_pseudo.py`에 이미 있는 것을 그대로 씁니다(zero / permute / swap /
unseen). 저쪽에 대응물을 쓰면 됩니다 — pseudo-sequence만 바꿔 넣고 예측 core를 받는
inference 스크립트입니다.

#### B-2 실행 — `allele_swap_core.py` (우리 쪽)

```bash
cd codes/custom_codes
python -I allele_swap_core.py --zero-gate-control        # 행당 8개 swap, test 전체
```

```bash
python -I allele_swap_core.py --n-swaps 0                # 67개 allele 전부, 비용 8배
python -I allele_swap_core.py --limit 500                # 모양만 빠르게
python -I allele_swap_core.py --axes swap zero permute unseen --zero-gate-control
```

> **교란 축 (2026-12-27 추가).** `--axes` 기본값은 `swap` 하나이고, 아래 결과표는
> 그 축의 값입니다. 나머지 세 축의 설계와 실행법은 §7 할 일 목록에 있습니다.

각 peptide의 **실제 allele로 뽑은 core가 기준**이고, allele을 다른 실제 allele로 바꿔
다시 뽑아 **예측 9-mer가 달라진 비율**을 냅니다. 라벨이 필요 없으니 B-1의 36행이 아니라
**test 6,407행 전체**에서 돕니다.

- **`--zero-gate-control`을 꼭 같이 주세요.** 모든 `cond_gate`를 0으로 강제하고 다시
  재서 이동률이 **정확히 0**인지 확인합니다. 형식적인 체크가 아닙니다 — 측정된 움직임이
  conditioning 경로를 통해 온 것이지 이 스크립트의 배치·인코딩 차이에서 온 게 아님을
  증명합니다. 0이 아니면 모델이 아니라 측정이 틀린 것이라 거기서 멈춥니다.
- **peptide 밖을 가리킨 pick은 빈 문자열이 아니라 인덱스로 표현합니다.** 전부 `""`로
  뭉개면 안 움직인 pick이 움직인 것처럼 보이고(control이 깨짐), `""`를 값으로 취급하면
  서로 다른 두 pick이 같아 보입니다. 이건 `core_baseline`의 `same_core`와 **일부러
  다릅니다** — 그쪽은 "같은 9-mer를 추적하는가"를 묻고 비-core는 아무것도 추적하지
  않지만, 이쪽은 "allele이 바뀌었을 때 pick이 움직였는가"를 묻고 제자리에 있는 pick은
  그게 어디든 움직이지 않은 것입니다. `swaps_with_empty_core`로 그 비율을 같이 냅니다.
- 문자열 기준과 **인덱스 기준 이동률을 둘 다** 냅니다. 한 peptide 안에서 9-mer가
  반복되면 인덱스는 움직여도 문자열은 그대로일 수 있습니다.

여기서 확인한 것(체크포인트가 없어 무작위 초기화 모델로): `cond_gate`를 2.0으로
강제하면 이동이 **검출되고**(string 2.5%, 그 세팅에서), 0으로 두면 **정확히 0**입니다.
swap에 자기 allele이 섞이지 않는 것도 확인했습니다. 즉 배관은 맞고, 실제 숫자는 학습된
gate로 그 기계에서 나옵니다.

#### ✅ B-2 결과 — 2026-12-26, test 6,407행 × 8 swap = 51,256 swap

전체는 `project_status.md` §5.16(c). 요약:

| | shift(9-mer) | 한 번이라도 움직인 행 |
|---|---|---|
| phase2 | 0.0647 | 0.146 |
| phase3 | 0.2010 | 0.419 |
| no-routing | 0.2230 | 0.458 |
| **DeepMHCII** | **0.6027** | **0.965** |

- **zero-gate control 세 arm 전부 정확히 `0.000000`** — 측정된 움직임은 conditioning
  경로에서 온 것이 맞습니다.
- `cond_gate` 크기 순서(phase2 < phase3 < no-routing)와 이동률 순서가 **일치**합니다.
  gate가 효과를 뭉개고 있다는 신호는 없습니다.
- **저쪽 conditioning은 실제로 쓰입니다** — §6의 routing null과 **반대 형태**의
  결과입니다. 다만 이동률은 "움직인다"만 말하고 "옳게 움직인다"는 말하지 않으므로,
  B-1(29/36 vs 7–9/36)과 **반드시 같이** 인용하세요.

#### ✅ B-2 저쪽 대응물 — 작성 완료 (2026-12-26)

`deepmhcii_swap_infer.py`(저쪽 venv에서, clone 밖에서 `-I`로 실행) +
`deepmhcii_swap.py`(우리 쪽, `emit` / `report`). 아래 "clone 후에 작성" 지시는
그대로 따랐고, 실제로 읽어 보니 두 가지가 달랐습니다:

1. **`MHCIIDataset`은 이름으로 조회하지 않습니다.** `(mhc_name, peptide_seq,
   mhc_seq, score)` 튜플의 **3번째 원소를 그대로 인코딩**합니다. 이름으로 찾는 건
   `get_binding_data` 쪽이고, data_list를 직접 만들면 서열이 우리 손에 있습니다.
   그래서 swap은 튜플에 **바뀐 allele의 pseudo-sequence를 넣는 것**이 전부이고,
   이름은 행 식별용 라벨입니다.
2. **`yaml`이 아니라 `ruamel.yaml`** 입니다(venv에 pyyaml이 없습니다).

규약 일치는 "같은 seed로 다시 뽑기"로 하지 **않았습니다.** 같은 seed면 아마 같겠지만,
"아마"는 이 프로젝트가 출처 불명 숫자를 만들어 온 방식입니다. 대신:

- swap 집합은 우리 쪽 `build_swaps`(복사본 아니라 **그 함수**)가 만든 목록을
  `reports_swapset.tsv`로 **파일에 적어 넘깁니다**. 51,256행이 양쪽에서 같은 건
  우연이 아니라 같은 파일이기 때문입니다.
- 이동 판정도 양쪽 다 **같은 `shift_stats`** 를 통과합니다. 저쪽 스크립트는 core
  인덱스만 적고, "peptide 밖 pick은 인덱스로"·"판정은 9-mer 문자열"은 우리 쪽에서
  한 번만 구현돼 있습니다.
- `report`는 받은 picks의 reference 행이 0..n−1 정확히 한 번씩인지, swap이 swap
  집합과 **행 단위로** 같은지 검사하고, 다르면 숫자를 내지 않고 멈춥니다.

**정렬 자가검증(이게 핵심입니다).** 같은 경로로 `binding.cartcell.txt` 36행을 다시
점수 내서 `--mode binding` 로그의 pick과 대조 → **36/36 전부 일치**(29/36도 재현).
score 인덱스와 peptide 인덱스가 어긋났으면 0.6027은 전부 무의미했을 텐데, 어긋나지
않았습니다. 읽어 보니 `masks[:, None, -conv_out.shape[2]:]`의 꼬리 자르기가 정확히
유효 시작점 `0..L−9`에 대응시킵니다 — 그래서 **저쪽은 peptide 밖 pick이 구조적으로
불가능**합니다.

> **재학습은 필요 없었습니다.** `--mode train`이 남긴 20개 모델을 `pooling=False`로
> 다시 불러 forward만 합니다(57,663행 × 20 모델, 수 분). night_runner에 넣을 일이
> 아니었습니다.

**돌리는 법 (처음부터):**

```bash
cd codes/custom_codes
python -I deepmhcii_swap.py emit                      # reports_swapset.tsv (+_pseudo)
```

```bash
# 저쪽 venv에서, clone 밖에서. --selftest-binding은 빼지 마세요 -- 정렬이 깨지면
# 아래 report의 숫자가 전부 조용히 틀립니다.
"<DeepMHCII_clone>/.venv39/Scripts/python.exe" -I deepmhcii_swap_infer.py \
  --clone "<DeepMHCII_clone>/DeepMHCII" \
  --selftest-binding "<DeepMHCII_clone>/DeepMHCII/data/binding.cartcell.txt"
```

```bash
python -I deepmhcii_swap.py report                    # 양쪽 나란히
```

> **`reports_swapset.tsv`와 `reports_deepmhcii_swap_picks.tsv`는 2.3 MB씩이라
> `.gitignore`에 있습니다.** 다시 만들면 **같은 집합인지**만 확인하세요 — 비교가
> 기대는 성질은 그것 하나입니다. sha256:
>
> ```
> 8419137607adb42f522881c68041d53462c6ae1dd8b0cb030b9ec2532bc1e02a  reports_swapset.tsv
> 69710f27fe1d9341067c36c83e9da0302803f91422fe75756cfee41500d67f92  reports_swapset_pseudo.tsv
> c400c9dcdb2545c3dd4e6a664bcee6de3474835702ce1405fe23f4b5794843d2  reports_deepmhcii_swap_picks.tsv
> ```
>
> 교란 축 두 개도 같은 이유로 제외돼 있습니다 (2026-12-27 측정분). `permute`/`unseen`의
> `_pseudo.tsv`는 68개 실제 allele **뒤에 51,256개 합성 서열이 붙어** 2.6 MB입니다 —
> 그래서 `swap`과 달리 sidecar도 추적하지 않습니다.
>
> ```
> d9bd9b7240a9493e25e88e6dd4c067761ac3864ae7f74c58b192bb91238bf763  reports_swapset_permute.tsv
> afd162e7c9d0a058addcdfbde2a05332e76a2f0ffa38efe908351b228d816c79  reports_swapset_permute_pseudo.tsv
> ff13d8b8356d699c8950c1299d38ecb010ae6973cc50bac59f24d21433779669  reports_swapset_unseen.tsv
> b293ebe16699161fb1a624c7288445e84d666c0975478623d35e0eb95fd7195e  reports_swapset_unseen_pseudo.tsv
> a2fcbc0c6f66a7f51724481d6e6254c41ec1ce12a978045a5574b29b6a5d8e5d  reports_deepmhcii_swap_picks_permute.tsv
> 91193a310585376cbf6785ad9e6748dd6ad7383671835261055b11c054d894d9  reports_deepmhcii_swap_picks_unseen.tsv
> ```
>
> 앞의 둘이 다르면 swap 집합이 바뀐 것이므로 **저쪽도 다시 점수 내야** 합니다.
> (`report`가 행 단위로 검사해서 어긋나면 멈추지만, 체크섬이 더 빠릅니다.)

#### B-2 저쪽 대응물 — 원래 지시 (2026-12-26 결정)

지금 쓰면 저쪽 `Model` API를 추측하게 되고, 그건 이 프로젝트에서 이미 사고가 난
패턴입니다. clone 한 뒤에 쓰되, 백지에서 시작하지 마세요 — **`--mode binding`이 이미
예측 core를 계산합니다**(라벨과 비교해 29/36을 냈으니까). 그 경로를 재사용하는 게
전부입니다.

clone 후 읽을 것, 이 순서로:

1. `main.py`의 `--mode binding` 분기 — 예측 core를 **어떤 함수가** 내놓는지, 그리고
   `pdb` 단위로 결과를 어떻게 모으는지. **B-1의 McNemar에 필요한 per-row picks도 같은
   자리에서 나옵니다** — `pdb <TAB> core` TSV로 떨구는 게 이때 같이 할 일입니다.
2. `deepmhcii/models.py`의 `Model.get_scores` 계열 — forward를 어떤 시그니처로 부르는지.
3. `deepmhcii/datasets.py`의 `MHCIIDataset` — `mhc_seq`를 **allele 이름으로 조회**하므로,
   swap은 이름이 아니라 **넘기는 pseudo-sequence 자체를 바꿔야** 합니다
   (§5.5의 입력 검증에서 확인된 동작: 3열은 파싱만 하고 버리고 실제 서열은 `mhc_seq`에서
   옴). 이 한 가지가 저쪽 swap 구현의 전부입니다.

맞춰야 할 규약은 `allele_swap_core.py`와 **같게** 두세요 — 같은 test 6,407행, 행당 같은
swap 집합(같은 seed), 이동 판정은 9-mer 문자열, peptide 밖 pick은 인덱스로 표현. 안
맞추면 두 이동률이 비교 가능한 수가 아닙니다.

> **B-2가 B-1보다 중요합니다.** B-1은 n=36에 DRB1 편중이고 정답이 allele에 의존하지
> 않아, 잘해야 "둘 다 core를 찾는다"까지입니다. B-2는 우리 질문에 직접 답하고,
> 표본이 177배 크며, 라벨이 필요 없습니다. **순서를 B-2 먼저로 잡아도 됩니다.**

#### 돌리는 법

`--mode binding`은 학습을 하지 않고 train 모드 체크포인트를 재사용하므로, 5cv와
별개로 **`--mode train`을 한 번 돌려야** 합니다(20 모델, 13–32분). 그리고 생성된
config에는 `binding` 키를 빼뒀으니 더해야 합니다:

```yaml
# configure/data_cartcell.yaml 에 추가
binding: data/binding.txt
```

```bash
python main.py -d configure/data_cartcell.yaml -m configure/deepmhcii_cartcell.yaml --mode train
python main.py -d configure/data_cartcell.yaml -m configure/deepmhcii_cartcell.yaml --mode binding
```

> **`binding` 블록의 `peptide_len`은 저쪽이 40을 씁니다**(padding 블록의 25와 별개).
> 건드리지 마세요 — 이 51행에는 19 aa짜리(`3PDO`)와 23 aa짜리(`1YMM`)가 있어서
> 25로 낮추면 잘립니다.

### 5.6 🚨 양성 클래스 정의가 다릅니다 — 분류 비교의 전제

입력 변환을 검증하다 발견했습니다. **우리 `label`과 DeepMHCII의 `CUTOFF`은 서로 다른
IC50 임계값입니다.**

| | 임계값 | affinity | train 양성 비율 |
|---|---|---|---|
| **우리 `label`** | **8.71 nM** (`config/data.json`의 `affinity_threshold: 0.8`) | 0.8 | **5.07%** |
| **DeepMHCII `CUTOFF`** | **500 nM** (`1 − log(500)/log(50000)`) | 0.4257 | **35.93%** |

저쪽 `evaluation.py`의 `get_auc`는 `roc_auc_score(targets >= CUTOFF, scores)` —
**정답을 500 nM에서 이진화**합니다. 우리 AUROC·AUPRC는 8.71 nM 라벨 기준입니다.
**그대로 맞대면 양성 비율이 7배 다른 두 지표를 비교하게 됩니다.** AUPRC는 양성
비율에 직접 의존하므로 특히 무의미해집니다(기준선이 0.05 대 0.36).

처리 방법 — **회귀 쪽은 영향이 없고 분류 쪽만 손봐야 합니다:**

- **Pearson r / MSE는 그대로 비교 가능합니다.** 양쪽 다 연속 `affinity`를 예측하고
  스케일이 같습니다(`1 − log(IC50)/log(50000)`, 실측 bit-identical).
- **분류는 같은 임계값에서 다시 계산해야 합니다.** 우리 예측은 이미 저장돼 있으므로
  **재학습 없이** test 예측의 AUROC·AUPRC를 500 nM 정답으로 다시 재면 됩니다.
  단 우리 `cls_prob` 헤드는 **8.71 nM 라벨로 학습된** 분류기이므로, 500 nM 정답에
  대고 재는 것은 "다른 임계값으로 학습된 분류기의 랭킹 성능"입니다. 그 사실을
  각주로 밝히거나, `reg_yhat`을 점수로 써서 양쪽 모두 "회귀 출력의 랭킹"으로
  통일하는 쪽이 더 깨끗합니다 — **저쪽이 정확히 그렇게 합니다**(sigmoid+MSE 출력을
  점수로 써서 AUC를 냄).
- **두 임계값 모두 보고하는 게 가장 안전합니다** (8.71 nM = 우리 학습 기준,
  500 nM = 분야 관행 + 저쪽 기준).

**스크립트가 준비돼 있습니다 — `threshold_sweep.py`.** 재학습 없이 저장된
체크포인트로 forward pass만 합니다. 다만 **체크포인트가 그 기계에만 있어서
거기서 돌려야 합니다**(여기서 돌리면 "no checkpoints at all"로 멈춥니다).

```bash
cd codes/custom_codes
python -I threshold_sweep.py                        # 8.71 nM + 500 nM, 두 점수 다
```

```bash
# 2차 복제 run set에도 같은 질문을 던질 때
python -I threshold_sweep.py \
  --out-dir phase2=reports_phase2_rep2 phase3=reports_phase3_rep2 \
            norouting=reports_norouting_rep2 \
  --out reports_threshold_rep2.json
```

출력: 모델 × 선택 규칙 × 임계값 × 점수 칸마다 AUROC·AUPRC, 그리고 사전 등록된 세 쌍의
차이에 paired bootstrap CI·양측 p. 추정기와 부트스트랩 규약은 `aggregate_gpu600.py`를
**가져다 쓰므로**(재구현 아님) 헤드라인 표와 같습니다 — 5-fold 앙상블, 1000회, 동일 행 짝.

여기서 돌려 본 자기정합성 확인 — **8.71 nM 임계값이 저장된 `label`을 정확히
재현합니다**(둘 다 test 325/6,407 = 5.07%). 500 nM은 2,297/6,407 = 35.85%.
즉 진단이 맞습니다.

> **`--score`가 `--nm`만큼 중요합니다.** `cls_prob`은 8.71 nM 라벨로 **학습된**
> 분류 헤드이고, `reg_yhat`은 회귀 출력입니다. **DeepMHCII는 회귀 출력을 점수로 써서
> AUC를 냅니다**(sigmoid+MSE). 따라서 비교 표의 like-for-like 칸은
> **`--score reg_yhat --nm 500`** 이고, 나머지는 맥락입니다. 기본값이 둘 다인 이유는
> 그 격차를 가정하지 말고 보라는 뜻입니다.

> **부수 효과 — `project_status.md` §1.2에 정정을 넣었습니다.** 그 줄이
> *"strong binder(≤500 nM) 비율 약 5%"*로 적혀 있었는데, 5.07%는 **8.71 nM** 비율입니다
> (500 nM이면 35.93%). 보고된 AUROC·AUPRC 숫자 자체는 유효합니다 — 세 모델이 같은
> 라벨을 쓰니까요. 틀린 것은 **서술**이고, 분야 관행(IEDB·NetMHCIIpan·DeepMHCII가
> 전부 500 nM)과 다른 기준으로 분류 성능을 보고해 왔다는 사실을 밝혀야 합니다.

### 5.7 공정 비교 조건

- **우리 train/test split과 동일한 5-fold 인덱스**로 학습할 것. 우리 fold는
  `KFold(shuffle=True, random_state=42)`이므로, 그 fold 배정을 그대로 뽑아
  **`cv_id.txt`(학습 행마다 fold 정수 1개, 행 수 일치)** 로 써 주면 됩니다.
  저쪽 논문의 BD2016 벤치마크 숫자를 인용하면 데이터가 달라 비교 불가입니다.
- **DeepMHCII도 수렴 확인부터.** 기본값이 **20 epoch**입니다 — 우리가 600을 쓰는
  것과 비교하면 극단적으로 짧습니다. 저쪽 기본값을 그대로 두면 "저쪽이 덜 학습해서
  졌다"는 반론을 닫지 못하고, 반대로 늘리면 저쪽 방법을 바꾸는 것이 됩니다.
  **양쪽 다 보고하는 게 안전합니다**: 기본 20 epoch(저쪽 방법 그대로) + 수렴까지
  늘린 버전(예산 반론 차단). 20 epoch이면 한 세트가 1–2시간이므로 둘 다 돌 수 있습니다.
- **선택 규칙을 명시할 것** — §5.3이 이 비교의 가장 큰 함정입니다.
- core 예측은 `core_baseline.py`의 **열거 기반 chance level 두 개**에 대고 재세요 —
  `1/n` 근사가 아닙니다. **A** 모델의 실제 출력 공간(T=17) 균일, **B** 유효 anchor
  window(L−9+1)만 균일. 9-mer가 한 peptide 안에서 반복될 수 있고 `same_core`가
  인덱스가 아니라 **9-mer 문자열**로 정의되므로 열거가 필요합니다.

ablation 축은 이미 코드에 있습니다:

| 축 | 거는 법 |
|---|---|
| dynamic routing | `config/norouting_gpu600.json` (`routing_iters: 1`) — gpu600·rep2에 이미 포함 |
| core conditioning | `core_conditioning: false` (phase2/phase3 양쪽 플래그) |
| MHC branch | `ablate_pseudo.py` — zero / permute / swap / unseen 4종, 재학습 불필요 |
| 판독부 | §9 4순위: `cls_logit`을 `‖v_pos‖−‖v_neg‖`에서 **무계 선형 head**로 (5 fold × 600, 약 5.75 h) — 단 **4.1/4.2 뒤에** |
| 외부 비교 | DeepMHCII interaction layer |

> **이 비교의 진짜 질문.**
>
> > **[정정 2026-12-27]** 이 블록은 원래 "우리 `CoreRegister`는 `mhc_vec`을 **core
> > 선택 이후에** 융합하므로 `pos_prob`가 구조적으로 allele에 의존할 수 없다"로
> > 시작했고, 근거로 `ablate_pseudo.py` 주석을 들었습니다. **둘 다 틀렸습니다** —
> > `models/common.py`가 `cond_gate * cos(mhc)`를 **softmax 이전에** 더하고,
> > gpu600 세 config 전부 `core_conditioning: true`입니다. 실측은
> > **0.065 / 0.201 / 0.223**(§5.16c)으로 0이 아닙니다.
>
> 그래서 질문은 "누가 AUROC 높나"가 아니라 **"core 선택을 allele에 조건화하는 게
> 실제로 이득인가"**이고, **양쪽 다 조건화 경로를 갖고 있으므로 "쓰는가"가
> 비교 대상입니다.** 실측된 답(§5.16):
>
> - 쓰긴 씁니다 — 이동률 0.065 / 0.201 / 0.223, `cond_gate` 크기 순서와 일치하고
>   zero-gate control은 정확히 0입니다.
> - 다만 **DeepMHCII의 1/3 수준**(0.6027)이고, 라벨된 36행에서 **저쪽이 더 민감하면서
>   동시에 더 정확**합니다(29/36 vs 7–9/36).
>
> **"세 모델의 core 추적이 동일(3.13 / 3.23 / 3.15배)하므로 이득이 없다"던 결론은
> 폐기합니다.** 그 배수는 **flank 교란**에서 잰 것이고, **allele 교란**에서는 세 모델이
> 동일하지 않습니다 — 0.065 대 0.223으로 **3.4배 차이**입니다. 교란 축이 다르면
> 모델 간 차이도 다르게 나오므로, 어느 축에서 쟀는지를 붙이지 않은 문장은 쓸 수 없습니다.

---

## 6. 이 프로젝트에서 반복되는 실수 유형

새로 합류하는 사람(또는 한 달 뒤의 나)이 같은 걸 또 밟지 않도록 적어 둡니다.
전부 실제로 일어난 일입니다.

1. **뒤처진 클론으로 판단하기** — 이 문서 이전 판 전체.
2. **주 기준 한 칸으로 세 규칙짜리 문장을 판정하기** — 12/07에 routing 회귀 기여를
   철회했다가 몇 시간 뒤 철회를 철회했습니다. 세 선택 규칙을 인용하는 문장은
   **여섯 칸 전부** 계산해야 합니다.
3. **`PHASE2_CONFIG` 빠뜨리기** — rep1, 10시간.
4. **부호 규약 섞기** — `no-routing − Phase3` 한 방향만 씁니다.
5. **추정기 섞기** — 5-fold 앙상블과 per-fold 평균을 같은 표에 넣지 않습니다.
6. **예산 확인 전에 모델 비교하기** — §5.2/§5.3 전체가 이것 때문에 폐기됐습니다.
7. **낡은 warm-start로 조용히 오염되기** — Phase2가 실패하면 Phase3를 돌리지 않습니다.

---

## 7. 사람이 해야 하는 일

- [x] ~~**4.1과 4.2 중 어느 쪽을 먼저 돌릴지 결정**~~ — 4.1이 2026-12-24/25에
      끝났습니다(§4.1a). 4.2(Phase2 1200)는 **아직 안 돌았고, 질문이 달라서 여전히
      유효합니다** — 4.1a가 답한 건 capsule arm의 예산이지 §5.12의 장기 학습 교란이
      아닙니다. 다만 4.1a가 "예산은 병목이 아니었다"를 보였으니, 4.2의 기대값도
      그만큼 내려 잡으세요.
- [x] ~~**§3·§7의 routing 서술을 §4.1a로 갱신**~~ — 완료 (2026-12-27). 갱신해 보니
      더 큰 구멍이 있었습니다: **`project_status.md`에 1200 런 기록이 아예 없었습니다**
      (§9가 아직 "1순위 예정"으로 적고 있었습니다). 연구 기록 쪽에 **§5.17**을 새로
      쓰고 trace 6,000행 × 2 arm에서 전부 재계산했습니다 — 판정·예산·타이밍 모두
      이 문서의 §4.1a와 일치합니다. 비용 서술은 **두 수를 분리**했습니다:
      capsule arm ÷ CNN = 1.6배(§5.14), **routing 자체 = 1.4배**(§5.17d). §7이
      routing의 이득을 1.6배에 대고 재던 것을 1.4배로 고쳤습니다.
      §5.5("남은 흠 — epoch 예산")도 닫았습니다.
- [ ] **§7 routing 정량 서술 철회를 Discussion까지 전파** (§9에 "담당 밖, 아직 열려 있음")
- [x] ~~**회의록 과제 — DeepMHCII 비교**~~ — 1차 완료 (2026-12-26). 성능·B-1·B-2
      전부 `project_status.md` §5.16.
- [x] ~~**B-2 교란 축 확장**~~ — **측정 완료 (2026-12-27).** 배관 `c3cd6c3`,
      결과는 `project_status.md` **§5.16d**. 전부 추론, 재학습 없음 — 우리 쪽
      24회 forward 약 7분, 저쪽 축당 약 1.5분. 게이트 셋 다 통과했습니다:
      zero-gate 대조 **12개 전부 `0.000000`**, `swap` 축이 §5.16c와 **비트 동일**,
      저쪽 정렬 자가검증 **36/36 일치**(두 축 모두).

      | 축 | phase2 | phase3 | no-routing | DeepMHCII |
      |---|---|---|---|---|
      | `swap` | 0.0647 | 0.2010 | 0.2230 | **0.6027** |
      | `zero` | 0.0654 | 0.1963 | 0.2337 | `--` (대응물 없음) |
      | `permute` | 0.0432 | 0.1547 | 0.1760 | **0.7715** |
      | `unseen` | 0.0626 | 0.2054 | 0.2304 | **0.7878** |

      실측이 바꾼 것 둘:

      - 🚨 **`zero`는 천장이 아니었습니다.** phase3에서 `swap` 1.02× / `unseen`
        1.05×로 넘습니다. `mhc_proj`가 **bias 있는 `nn.Linear`**라 올-제로 입력도
        `cos`를 0으로 만들지 못합니다 — `zero`는 conditioning을 끄는 게 아니라
        bias가 만드는 **한 점에 고정**하는 것이고, 고정된 한 점이 51,256개 점의
        상한일 이유는 없습니다. 다만 초과분(0.0047)은 `zero` 자신의 표준오차
        (≈0.0050) 안쪽이라, 쓸 수 있는 문장은 "초과됐다"가 아니라
        **"천장이라는 증거가 없다"**입니다. 위 `--zero-gate-control`(게이트를 0으로)
        쪽은 여전히 정확히 0이고, 그게 진짜 바닥입니다.
      - **`permute`가 `swap`의 0.67–0.79×** (저쪽은 1.28×) — 0이 아니라 `swap` 쪽에
        가깝습니다. **조성이 아니라 포켓 위치를 쓰고 있다**는 뜻입니다.
      - `unseen`은 **LOMO가 아닙니다.** 68 allele 전부로 학습된 가중치 그대로이고
        합성 지문은 분포 밖입니다 — 선을 긋고 쓰세요(§5.16d (iii)).

      **돌리는 법** — 다른 축(예: 실제 allele 하나를 완전히 빼는 LOMO 근사)을 더
      재려면 같은 순서입니다. 우리 쪽은 한 번에 끝나고, 저쪽은 축마다
      emit → infer → report 세 단계입니다:

      ```bash
      cd codes/custom_codes
      python -I allele_swap_core.py --axes swap zero permute unseen --zero-gate-control

      # 저쪽은 축마다 한 번씩 (zero 는 대응물 없음 -- 스크립트가 거부합니다)
      python -I deepmhcii_swap.py emit --axis permute --out reports_swapset_permute.tsv
      "<DeepMHCII_clone>/.venv39/Scripts/python.exe" -I deepmhcii_swap_infer.py \
        --clone "<DeepMHCII_clone>/DeepMHCII" \
        --swapset reports_swapset_permute.tsv \
        --pseudo  reports_swapset_permute_pseudo.tsv \
        --out     reports_deepmhcii_swap_picks_permute.tsv \
        --selftest-binding "<DeepMHCII_clone>/DeepMHCII/data/binding.cartcell.txt" \
        --selftest-out reports_deepmhcii_selftest_permute.tsv
      python -I deepmhcii_swap.py report --axis permute \
          --picks reports_deepmhcii_swap_picks_permute.tsv \
          --out   reports_deepmhcii_swap_permute.json
      ```

      - **`--axis`·`--n-swaps`·`--limit`은 emit/report가 같아야** 합니다. 다르면
        report가 행 단위 대조에서 멈춥니다(의도된 동작).
      - `--selftest-binding`을 빼지 마세요. 36행 pick을 12/23 로그
        (`reports_deepmhcii_cores.tsv`)와 대조해 **차이 0**이 나와야 그 축 숫자가
        유효합니다. score 인덱스와 peptide 인덱스가 어긋나면 **조용히** 틀립니다.
      - **저쪽 코드는 한 줄도 고치지 않습니다.** 합성 allele 이름과 서열은
        `_pseudo.tsv` sidecar에 같이 실려 가고 `deepmhcii_swap_infer.py`는 이미 모든
        이름을 거기서 찾습니다(못 찾으면 죽습니다). 측정 후 clone은
        `git status --porcelain`으로 확인했고 **`??` 추가뿐, 수정된 upstream 파일
        없습니다.**
      - 우리 쪽 축이 아직 안 재졌으면 나란히 표에 `--`를 찍고 **빈칸과 숫자를
        짝지어 인용하지 말라고** 알립니다 (`zero`가 지금 그 경우입니다).
- [x] ~~**§5.5 정정을 다른 절까지 전파**~~ — 완료 (2026-12-27). `project_status.md`
      §1.2·§1.3에는 그 서술이 **없었습니다**(§1.3은 이미 맞게 적혀 있었습니다).
      남아 있던 두 곳은 `ablate_pseudo.py`의 **런타임 print**(docstring만 고쳐져
      있었습니다)와 이 문서의 ablation 축 절이고, 둘 다 고쳤습니다. §4.1·§7은
      틀린 게 아니라 **교란 축이 빠져 있었던** 경우라 범위 블록을 넣었습니다 —
      "세 모델 동일"은 flank 축 한정이고, allele 축에서는 0.065 대 0.223으로
      **3.4배** 벌어집니다.
- [ ] **NetMHCIIpan-4.3 라이선스** — DTU 서버 접근 불가(HTTP 000)
- [x] ~~**DeepMHCII 사전학습 가중치 공개 여부 확인**~~ — 불필요해졌습니다. clone을
      우리 데이터로 직접 학습시켰고(train 1.2 h), 그게 오히려 공정 비교입니다.
- [ ] **선행 연구가 core 식별을 어떻게 평가하는지 문헌 조사** — 우리 `same_core_rate` +
      열거 기반 chance level(A/B)이 통용되는 방식인지, 우리가 새로 세운 기준인지.
      후자면 그 자체가 contribution입니다.

---

## 부록 — 산출물 지도

> ⚠️ **체크포인트와 복제 런 디렉터리는 저장소에 없습니다 — 그 GPU 기계에만 있습니다.**
> `.gitignore`가 `**/checkpoints/`와 `*.pt`를 제외하고(run당 24 MB), 복제 런
> `reports_{phase2,phase3,norouting}_rep2/`·`_repfull/`은 **집계 파일만 커밋돼
> 있습니다**(`reports_rep2_aggregate.json` 등). 따라서:
>
> - `diagnostics/probe_trunk_*.py`, `trunk_variance.py`, `grad_scale.py`,
>   `register_shift.py`는 **전부 저장된 체크포인트를 읽으므로 다른 기계에서 돌릴 수
>   없습니다.** 클론만 받아서는 재현되지 않습니다.
> - 특히 `TRUNK_SET=rep2` 프로브는 **그 기계의 `reports_*_rep2/checkpoints/`가
>   살아 있어야** 합니다. 지우지 마세요.
> - 4.1·4.2 런도 **그 기계에서** 돌려야 합니다 — warm-start가
>   `reports_phase2_gpu600/checkpoints/phase2_fold{k}.pt`를 읽습니다.

| 디렉터리 | 내용 | 저장소 |
|---|---|---|
| `reports_*_gpu600/` | **보고된 헤드라인 표의 출처.** 600 epoch × 5 fold × 3모델 | 리포트만 (체크포인트 제외) |
| `reports_{phase2,phase3,norouting}_rep2/` | 2차 전체 복제 (프로토콜 통과) | **GPU 기계에만** |
| `reports_{phase2,phase3,norouting}_repfull/` | 1차 전체 복제 (**프로토콜 위반, 인용 금지**) | **GPU 기계에만** |
| `reports_rep2_aggregate.{json,md}` · `reports_rep2_verdict.json` · `reports_repfull_delta.json` | 복제 판정 집계. 재현: `REP_SET=rep2 python diagnostics/reporting_rule_verdict.py` | 커밋됨 |
| `reports_gpu600_aggregate.{json,md}` | §5.10 헤드라인 표의 직접 출처 | 커밋됨 |
| `reports_trunk_probe/` · `reports_trunk_variance.json` | §5.12 동결 trunk 프로브 (학습 분산 포함) |
| `reports_register_shift_*_gpu600/` | core tracking + `core_calibration_baselines.json` |
| `reports_probe_*_long/` | CPU 시절 400 epoch 1-fold 프로브 (§5.7–5.8) |
| `reports_*_m2/`, `reports_*_final/` | CPU 50 epoch 라운드. **GPU 결과와 섞지 않습니다** |
| `deprecated_placeholder_era/` | placeholder 시절 산출물 (로컬 커밋 `9ed8756`, 인용 금지) |
| `config/*_gpu600.json` | 600 epoch · AUPRC 선택 설정 |
| `run_gpu600.sh` · `run_gpu600_analysis.sh` | gpu600 드라이버 (fold 단위 resume, stage 단위 `.status` 마크) |
| `diagnostics/` | 프로브·감사 11종. `README.md`에 각각의 역할 |
