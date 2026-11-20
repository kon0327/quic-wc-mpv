# Doladění skupiny MLP DINOv2 na KL akčních tokenů: QuIC L64 vs ASVD (2026-11-20)

## Zadání

Uživatel 2026-11-20 po vyhodnocení fází 1 a 2 ([2026-11-19-wc-high.md](2026-11-19-wc-high.md),
[2026-11-19-tandem-recovery.md](2026-11-19-tandem-recovery.md)):

- spojit vysoký rozpočet a doladění b (všechny parametry WC), začít s L64;
- nejlépe se sekvenční inicializací a s cílem lépe svázaným s KL;
- stejně doladit ASVD a porovnat (férovost);
- tandem zatím opustit, případně se k němu vrátit jako k nádstavbě laděné na KL;
- L256 až podle výsledku;
- vše zauditovat, commitnout (hotovo: `5c2aa37`) a spustit další experimenty.

## Plán (stanoveno před spuštěním ostrých běhů)

### Cíl doladění (nový modul `src/quic_wc/pilot/recover_kl.py`)

- Celý OpenVLA. Trénují se jen nahrazené vrstvy DINOv2, SigLIP, projektor i Llama 2 jsou zmrazené.
- Ztráta je stejná KL jako v M4-lite: `KL(p_ref ‖ p_student)` přes celý slovník na 7 akčních pozicích, teacher forcing
  na referenčních tokenech, průměr přes pozice a snímky.
  - Referenční tokeny: greedy tokeny nezměněného modelu z kalibrace 18. 11. (`teacher_actions.safetensors`).
  - Referenční log-pravděpodobnosti: jednou spočtené nezměněným modelem, cache FP16 (`ref_logp.pt`).
- Dávka 8 s pravým paddingem. Kauzální pozornost dělá padding přesným; pozice akcí ověřuje test.
- Paměť:
  - Llama běží s gradient checkpointingem.
  - Každá trénovaná vrstva má checkpoint na úrovni vrstvy (`layer_checkpoint`) a uvnitř 8 segmentů stupňů.
  - Vyhodnocení skládá váhy jen jednou (`frozen`), výsledky jsou totožné (test).
- Data a výběr: stejné jako ve fázi 1.
  - Trénink 995 snímků.
  - Holdout 123 snímků (epizody 1, 101, 219, 314) slouží k volbě LR a early stoppingu po 50 krocích.
  - Val 268 snímků se jen reportuje a hodnotí v M4-lite.
- 500 kroků, AdamW, 5 % warmup + kosinus, ořez gradientu 1.0, seed 0.

### Varianty

1. **QuIC L64 + b, cíl KL.** Start z nezávislých fitů fáze 2 (`2026-11-19-wc-high`, 46 vrstev). LR {1e-4, 3e-4,
   1e-3}; původně plánováno {3e-4, 1e-3, 3e-3}, změněno po kouřovém testu (viz Průběh).
2. **ASVD r50 (stejné bajty) + doladění, cíl KL.**
   - Trénují se oba faktory `A = U_r diag(s_r)`, `B = V_r` a bias, BF16 přes straight-through.
   - Start je přesně nasazené ASVD z M4-lite (ověřeno rovností součinu s `run.svd_weight`).
   - Bajty jsou stejné jako v plánu; běh skončí chybou, pokud nesedí.
   - LR {1e-4, 3e-4, 1e-3}, stejná mřížka jako u QuIC.
   - **Pravidlo férovosti:** když vyjde nejlepší LR na kraji mřížky (u kterékoli metody), přidá se jeden krok
     daným směrem.
3. **Kontrola cíle: QuIC L64 + b, cíl MSE příznaků** (`recover.py`, metoda fáze 1, `--layer-checkpoint`).
   - LR {1e-3, 3e-3}: 3e-3 vybrala fáze 1 u L16, pravidlo hloubkového škálování pro L64 dává zhruba polovinu.
   - Odpovídá na otázku, zda cíl KL pomáhá.

### Vyhodnocení M4-lite (plné, včetně free-running)

- Varianty: reference, QuIC L64, ASVD r50, 1., 2., 3., reference na konci.
- Párový bootstrap KL přes snímky i epizody, stejně jako ve fázi 2.

### Otázky

1. O kolik sníží doladění na KL hodnotu KL u QuIC L64 (6.04) a u ASVD r50 (9.57)?
2. Vede QuIC i po doladění obou metod (férové srovnání)?
3. Je cíl KL lepší než MSE příznaků (varianta 1 vs 3)?
4. Kde je QuIC L64 + b proti QuIC L128 bez doladění (1.81) a ASVD r128 (2.69)? Podle toho se rozhodne o L128 + b.
   L256 přijde na řadu až tehdy, když nestačí ani L128 + b.

### Odchylka od zadání: sekvenční inicializace se zatím nepoužívá

- Ve fázi 1 dalo doladění b ze sekvenční inicializace stejnou KL jako z nezávislé: 4.23 vs 4.21 při L16. Výhoda
  sekvenční kalibrace bez doladění (12.3 → 10.2) po doladění zmizela.
- Sekvenční fity L64 by stály ~4.5 h GPU.
- Varianty proto startují z nezávislých fitů. Sekvenční inicializaci lze doplnit, pokud by výsledky naznačovaly, že
  na startu záleží.
- Toto je moje rozhodnutí, uživateli ho oznamuji.

## Průběh

- Kód: `recover_kl.py` (nový); `recover.py` (`Trainable`, `frozen`, `layer_checkpoint`, `LowRankTrainable`,
  `save_lowrank`, `lowrank_weight`, `asvd_factors`, volba `--layer-checkpoint`); `m4_lite.py` (druh náhrady
  `lowrank`).
- Testy: `tests/test_recover.py` +4:
  - export, nasazení a přesná rovnost u low-rank;
  - `frozen` a `layer_checkpoint` nemění výstup ani gradienty;
  - pozice akcí při pravém paddingu odpovídají `logits[0, -7:]` z M4-lite.
- **Kouřové testy** (`artifacts/pilot/2026-11-20-kl-recovery/smoke_2026-11-20/`, naměřeno):
  - Vznikly cache `vla_frames.pt` (836 MB) a `ref_logp.pt` (622 MB, 56 s).
  - Argmax reference = tokeny učitele u 99.97 % pozic.
  - **Výchozí val KL sedí s M4-lite:** QuIC L64 6.032 (M4-lite 6.041), ASVD r50 9.559 (9.572). Rozdíl dělá
    numerika dávky s paddingem proti dávce 1.
  - QuIC L64: špička paměti 16.8 GB, ~5 s na krok.
    - LR 1e-3 bez warmupu (4 kroky): holdout KL 5.77 → 12.1 po 2 krocích.
    - LR 1e-4, 30 kroků: holdout KL 5.77 → 4.88, val 6.03 → 5.05.
  - ASVD r50: 16.7 GB, ~1.2 s na krok. LR 1e-4, 30 kroků: holdout 9.83 → 7.35, val 9.56 → 6.93. Kontrola bajtů
    i export prošly.
  - Kontrola cíle příznaků: 3.7 GB, 4.4 s na krok. LR 3e-3 bez warmupu (20 kroků) se rozjela, holdout relL2
    0.68 → 1.08.
  - **Důsledek:** mřížky LR posunuty níž, viz Varianty. Dlouhé běhy mají warmup 25 kroků.
- Odhad času (z kouřových testů, interpretace): ASVD ~40 min, QuIC ~2.3 h, kontrola ~1.3 h, M4-lite ~15 min.
  Celkem ~4.5 h.
- Běh: `artifacts/pilot/2026-11-20-kl-recovery/run.sh` (fronta: ASVD → QuIC → kontrola → plán → M4-lite).

## Průběh ostrých běhů

- **ASVD r50, cíl KL** (10:55–11:25, exit 0; `kl_asvd_r50/run.json`, `.log`), naměřeno:

  | LR | nejlepší krok | holdout KL | holdout top-1 | val KL | val top-1 |
  |---|---:|---:|---:|---:|---:|
  | výchozí | — | 9.83 | — | 9.56 | — |
  | 1e-4 | 450 | 3.87 | 0.555 | 3.77 | 0.550 |
  | 3e-4 | 500 | 4.57 | 0.506 | 4.45 | 0.497 |
  | 1e-3 (vybráno) | 500 | 3.69 | 0.329 | 3.82 | 0.325 |

  - **Zjištění:** cíl KL(ref‖student) lze snížit i řešením, které shodu top-1 zhorší. LR 1e-3 má nejnižší holdout KL,
    ale top-1 0.33 proti 0.55 u 1e-4. Plató od kroku ~100 (KL 3.7–3.9, top-1 ~0.32).
  - *Interpretace:* student rozprostře pravděpodobnost, tedy zploští rozdělení. Tím sníží KL na snímcích s velkou
    chybou, kde průměr KL dominuje (p95 ≫ průměr), ale přijde o argmax. Pro greedy dekódování akcí je to horší řešení.
  - Výběr podle holdout KL je předregistrovaný, proto se exportovalo LR 1e-3.
  - Vybrané LR je na kraji mřížky, takže podle pravidla férovosti přibude 3e-3.
  - **Doplňkové kroky (rozhodnuto 11:30, poběží po frontě, mimo předregistraci):**
    - ASVD LR 3e-3 podle pravidla kraje mřížky;
    - export ASVD LR 1e-4, tedy řešení s nejlepším top-1, jako samostatná varianta.
    - Obojí se vyhodnotí druhým během M4-lite, aby bylo vidět, jak se rozdíl top-1 promítne do free-running shody.
- **QuIC L64, cíl KL** (od 11:25, průběžně): LR 1e-4 holdout KL 5.77 → 2.47, top-1 0.652 v kroku 500 (train KL 0.47).
  LR 3e-4 v kroku 500 holdout 3.73 a top-1 0.330, tedy stejné zploštělé řešení jako ASVD 1e-3. LR 1e-3 v kroku 250
  holdout 3.90 a top-1 0.310.
  - U QuIC se tedy zploštělé řešení objevuje od LR 3e-4.
- **Navazující fronta** `run2.sh`, spuštěna ~12:50. Čeká na konec `run.sh` a pak pustí:
  - ASVD LR 3e-3 (kraj mřížky);
  - ASVD LR 1e-4 jako samostatnou variantu;
  - QuIC LR 3e-5 (kraj mřížky, pokud QuIC vybere 1e-4);
  - druhý běh M4-lite (`m4b/`).
  - Výsledná předregistrovaná varianta každé metody bude nejlepší holdout KL přes celou rozšířenou mřížku.
- **QuIC L64, cíl KL**: hotovo 13:49, exit 0.
  - Vybráno LR 1e-4, nejlepší krok 500 (poslední, holdout ještě klesal).
  - Holdout KL 5.77 → 2.47. Val podle dávkového měření 6.03 → 2.49.
  - LR 1e-3 dopadlo jako 3e-4: zploštělé řešení s holdout KL ~3.8 a top-1 ~0.31.
- **Kontrola cíle příznaků, QuIC L64**: hotovo 15:06, exit 0.
  - LR 1e-3: krok 450, holdout relL2 0.684 → 0.430, val 0.713 → 0.443, 4.5 s na krok, train relMSE 0.155.
  - LR 3e-3: rozjelo se, holdout 0.788 v kroku 500.

## Výsledky M4-lite, první běh (naměřeno 2026-11-20 15:17)

Zdroj: `m4/results.md`, `.json`; 268 val snímků.

| varianta (⌀ 6.1 % bajtů) | relL2 pilot ⌀ | in-situ relL2 ⌀ / max | tf top-1 | tf KL | tf KL p95 | free = ref | free všech 7 | free = dataset | gripper flip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| QuIC L64 | 0.318 | 0.315 / 0.49 | 0.453 | 6.04 | 22.9 | 0.303 | 0.004 | 0.180 | 0.116 |
| ASVD r50 | 0.414 | 0.404 / 0.65 | 0.345 | 9.57 | 29.1 | 0.272 | 0.000 | 0.177 | 0.231 |
| QuIC + b, cíl KL | 0.331 | 0.412 / 0.58 | 0.648 | 2.50 | 12.4 | 0.373 | 0.022 | 0.240 | 0.056 |
| ASVD + b, cíl KL (LR 1e-3) | 0.456 | 0.934 / 4.20 | 0.324 | 3.82 | 7.1 | 0.299 | 0.000 | 0.267 | 0.422 |
| **QuIC + b, cíl příznaků** | 0.478 | 0.633 / 0.83 | **0.744** | **1.72** | 10.4 | **0.442** | **0.101** | **0.305** | 0.052 |
| *srovnání: QuIC L128 bez doladění (12.1 %)* | 0.232 | 0.225 / 0.33 | 0.731 | 1.81 | 11.0 | 0.441 | 0.101 | 0.300 | 0.045 |

**Párový bootstrap** (`bootstrap.py` → `bootstrap_m4.txt`; poměr KL a/b, CI 95 %):

| a / b | poměr | CI přes snímky | CI přes epizody | epizody, kde je b lepší |
|---|---:|---|---|---:|
| QuIC L64 / QuIC + b KL | 2.41 | [2.23, 2.61] | [2.22, 2.68] | 10/10 |
| ASVD r50 / ASVD + b KL | 2.51 | [2.41, 2.60] | [2.32, 2.67] | 10/10 |
| ASVD + b KL / QuIC + b KL | 1.53 | [1.41, 1.65] | [1.40, 1.67] | 10/10 |
| QuIC + b KL / QuIC + b příznaky | 1.46 | [1.34, 1.60] | [1.31, 1.64] | 10/10 |
| QuIC L128 / QuIC L64 + b příznaky | 1.06 | [0.95, 1.18] | [0.89, 1.29] | 5/10 |

### Závěry prvního běhu

- **Otázka 1 (naměřeno):** doladění na KL snižuje KL u QuIC 2.4× (6.04 → 2.50) a u ASVD 2.5× (9.57 → 3.82).
- **Otázka 2 (naměřeno, pro cíl KL):** QuIC vede i po doladění obou metod, KL 1.53× nižší, 10/10 epizod. Vybraná
  varianta ASVD je ale zploštělé řešení: top-1 0.32 a gripper flip 0.42. Její free = dataset 0.267 je přesto vyšší
  než u QuIC + KL (0.240). Doplňková varianta ASVD LR 1e-4 a rozšíření mřížky běží v `run2.sh`.
- **Otázka 3 (naměřeno, proti očekávání):** cíl MSE příznaků je lepší než cíl KL, a to i v KL samotné: 1.72 vs 2.50,
  poměr 1.46, 10/10 epizod. Lepší je také ve všech free-running metrikách.
  - Premisa „cíl lépe svázaný s KL pomůže“ tedy při L64 neplatí.
  - *Interpretace:* cíl KL se silně přeučuje (train KL 0.47 vs holdout 2.47). 7 tokenů na snímek je slabý signál
    pro ~10⁷ parametrů z 995 snímků. Cíl příznaků dává 256 × 1024 hodnot na snímek a rozdíl mezi tréninkem a
    holdoutem je malý (train relMSE 0.155, tedy relL2 ≈ 0.39, holdout relL2 0.43).
  - Fáze 1 (a a c zhoršovaly KL) to nevyvrací: problém tam byl v kapacitě módů a/c, ne v cíli.
- **Otázka 4 (naměřeno):** QuIC L64 + b s cílem příznaků (6.1 % bajtů) je statisticky na úrovni QuIC L128 bez
  doladění (12.1 %), poměr 1.06 s CI přes 1, a v free-running metrikách stejný.
  - *Interpretace:* doladění tedy nahradí zdvojnásobení rozpočtu a přidává k němu nula bajtů.
- **Lokální chyba** (pilot a in-situ relL2) po doladění roste, zatímco KL klesá. Potvrzuje se to z fáze 1: lokální
  relL2 vrstvy není pro skupinu dobrý ukazatel.
- **Férovost pro cíl příznaků chybí:** ASVD se na příznaky zatím nedoladilo. Doplňuje to `run3.sh`, viz níže.

## Navazující kroky (rozhodnuto 2026-11-20 15:30, mimo předregistraci)

- `run3.sh`, spustí se po `run2.sh`:
  - ASVD r50 + b s cílem příznaků: `recover.py` nově podporuje ASVD (`install` s `LowRankTrainable`, export
    `lowrank`, kontrola bajtů). Mřížka LR {3e-5, 1e-4, 3e-4, 1e-3, 3e-3} je širší než u QuIC, což zvýhodňuje
    baseline (konzervativní).
  - QuIC + b s cílem příznaků při LR 3e-4, protože vybrané 1e-3 bylo na kraji mřížky.
  - M4-lite `m4c/`.
- Kouřový test ASVD s cílem příznaků (`smoke_2026-11-20/feat_asvd`, 40 kroků, LR 1e-4): 0.2 s na krok, 3.1 GB,
  holdout relL2 0.898 → 0.667, export `lowrank` a kontrola bajtů prošly.
- Testy: +1 (`install` ASVD), celkem 97 passed.

## Navazující běhy a konečné výsledky (naměřeno 2026-11-20, `run2.sh` 15:17–16:35, `run3.sh` 16:35–17:25, vše exit 0)

**Tréninkové běhy** (holdout; val podle dávkového měření v `recover_kl`, u cíle příznaků relL2):

| běh | vybrané LR, krok | holdout | val |
|---|---|---:|---:|
| ASVD, cíl KL, LR 3e-3 | 3e-3, 350 | KL 3.80 (top-1 0.32, zploštělé řešení) | KL 3.99 |
| ASVD, cíl KL, LR 1e-4 (opakování) | 1e-4, 450 | KL 3.73 | KL 3.68 |
| QuIC, cíl KL, LR 3e-5 | 3e-5, 500 | KL 1.71 (top-1 0.72; train KL 0.17) | KL 1.77 |
| ASVD, cíl příznaků, LR {3e-5…3e-3} | 3e-3, 500 | relL2 0.488 (1e-3: 0.488; 3e-4: 0.517) | 0.497 |
| QuIC, cíl příznaků, LR 3e-4 | 3e-4, 500 | relL2 0.418 (1e-3: 0.430) | 0.428 |

**Výsledné předregistrované volby** (nejlepší holdout přes rozšířenou mřížku):

- ASVD s cílem KL zůstává LR 1e-3 (holdout 3.69; 3e-3 má 3.80, 1e-4 má 3.87, resp. 3.73).
- QuIC s cílem KL je nově LR 3e-5 (1.71 proti 2.47 u 1e-4).
- ASVD s cílem příznaků je LR 3e-3; mezi 1e-3 a 3e-3 je plató, takže rozšíření mřížky nahoru už není potřeba.
- QuIC s cílem příznaků je nově LR 3e-4 (0.418 proti 0.430).

**Nedeterminismus (naměřeno):** běh ASVD s LR 1e-4 a stejným seedem dal napodruhé holdout KL 3.73 místo 3.87
(val 3.68 vs 3.77), tedy rozdíl ~4 %. *Interpretace:* jde o nedeterministické GPU kernely (flash-attention backward,
atomické součty). Rozdíly pod ~5 % proto nelze brát jako průkazné bez opakování.

**M4-lite** (`m4/`, `m4b/`, `m4c/`; reference ve všech třech během free = dataset 0.8364, konzistentní):

| varianta (⌀ 6.1 % bajtů) | tf top-1 | tf KL | tf KL p95 | free = ref | free všech 7 | free = dataset | gripper flip |
|---|---:|---:|---:|---:|---:|---:|---:|
| QuIC L64 | 0.453 | 6.04 | 22.9 | 0.303 | 0.004 | 0.180 | 0.116 |
| ASVD r50 | 0.345 | 9.57 | 29.1 | 0.272 | 0.000 | 0.177 | 0.231 |
| ASVD + b KL, 1e-3 (předreg.) | 0.324 | 3.82 | 7.1 | 0.299 | 0.000 | 0.267 | 0.422 |
| ASVD + b KL, 1e-4 | 0.553 | 3.69 | 15.9 | 0.336 | 0.008 | 0.210 | 0.078 |
| ASVD + b KL, 3e-3 | 0.303 | 3.99 | 7.6 | 0.287 | 0.000 | 0.252 | 0.452 |
| ASVD + b příznaky, 3e-3 (předreg.) | 0.658 | 2.71 | 14.4 | 0.386 | 0.063 | 0.255 | 0.067 |
| QuIC + b KL, 1e-4 | 0.648 | 2.50 | 12.4 | 0.373 | 0.022 | 0.240 | 0.056 |
| QuIC + b KL, 3e-5 (předreg.) | 0.733 | 1.77 | 10.4 | 0.447 | 0.086 | 0.309 | 0.045 |
| QuIC + b příznaky, 1e-3 | 0.744 | 1.72 | 10.4 | 0.442 | 0.101 | 0.305 | 0.052 |
| **QuIC + b příznaky, 3e-4 (předreg.)** | **0.784** | **1.25** | **8.2** | **0.468** | **0.119** | **0.329** | 0.049 |
| *QuIC L128 bez doladění (12.1 %)* | 0.731 | 1.81 | 11.0 | 0.441 | 0.101 | 0.300 | 0.045 |
| *ASVD r128 nezávisle / sekvenčně (15.7 %)* | 0.655 / 0.780 | 2.69 / 1.32 | — | — | 0.030 / 0.172 | 0.239 / 0.351 | — |

**Párový bootstrap** (`bootstrap_final.txt`; poměr KL a/b, CI 95 %):

| a / b | poměr | CI přes snímky | CI přes epizody | epizody, kde je b lepší |
|---|---:|---|---|---:|
| ASVD + b příznaky / QuIC + b příznaky | 2.17 | [2.02, 2.34] | [1.99, 2.36] | 10/10 |
| ASVD + b KL (1e-3) / QuIC + b KL (3e-5) | 2.16 | [1.96, 2.39] | [1.89, 2.48] | 10/10 |
| ASVD + b KL (1e-4) / QuIC + b KL (3e-5) | 2.08 | [1.91, 2.27] | [1.94, 2.25] | 10/10 |
| QuIC + b KL (3e-5) / QuIC + b příznaky (3e-4) | 1.42 | [1.28, 1.58] | [1.22, 1.68] | 9/10 |
| ASVD + b KL (1e-3) / ASVD + b příznaky | 1.41 | [1.30, 1.54] | [1.25, 1.60] | 9/10 |
| QuIC L128 bez doladění / QuIC L64 + b příznaky | 1.46 | [1.30, 1.63] | [1.20, 1.77] | 8/10 |

## Konečné závěry (2026-11-20)

- **Otázka 2, férové srovnání (naměřeno):** QuIC vede nad stejně doladěným ASVD se stejnými bajty u obou cílů.
  - KL je 2.2× nižší u cílů příznaků i KL, 10/10 epizod.
  - Platí to i proti ASVD s nejlepším top-1 (LR 1e-4): poměr 2.08.
  - ASVD dostalo stejnou nebo širší mřížku LR.
  - Výhoda QuIC (1.6× bez doladění) se doladěním nezmenšila, spíš vzrostla.
- **Otázka 3 (naměřeno):** cíl MSE příznaků DINOv2 je u obou metod lepší než cíl KL. Platí to i po rozšíření mřížky,
  kde se QuIC s cílem KL zlepšil z 2.50 na 1.77: poměr 1.42 u QuIC (9/10 epizod) a 1.41 u ASVD (9/10).
  - *Interpretace:* cíl KL se přeučuje (QuIC 3e-5: train KL 0.17 vs holdout 1.71) a má zploštělé lokální řešení.
    Hustý signál příznaků generalizuje lépe.
- **Otázka 4 (naměřeno):** QuIC L64 + b s cílem příznaků (6.1 % bajtů, KL 1.25) je lepší než:
  - QuIC L128 bez doladění (12.1 %, KL 1.81): poměr 1.46, CI nad 1, 8/10 epizod;
  - nezávislé ASVD r128 (15.7 %, KL 2.69).
  - Blíží se sekvenčnímu ASVD r128 (15.7 %, KL 1.32, free = dataset 0.351).
  - Stále je daleko od použitelnosti: free = dataset 0.33 proti 0.84 u reference.
- **Nevyřešené (omezení):**
  - Obě nejlepší varianty QuIC mají vybrané LR na dolním kraji rozšířené mřížky (KL 3e-5, příznaky 3e-4) a nejlepší
    krok 500, tedy poslední. Doladění ještě nekonvergovalo v LR ani v počtu kroků. Další zlepšení je
    pravděpodobné, ale nezměřené.
  - Nedeterminismus ~4 % mezi opakováními.
  - Rozšíření mřížek a doplňkové varianty jsou mimo předregistraci, v auditu jsou s časem rozhodnutí.
  - Sekvenční inicializace se nezkoušela.
- **Návrh dalšího kroku** (čeká na rozhodnutí uživatele, nespuštěno):
  1. QuIC L128 + b s cílem příznaků (a stejné ASVD), kde lze čekat KL pod 1.
  2. Delší doladění (např. 1500 kroků) a nižší LR u L64, abychom věděli, kde je strop.
  3. Volitelně kombinovaný cíl (příznaky + malá váha KL) proti přeučení cíle KL.
