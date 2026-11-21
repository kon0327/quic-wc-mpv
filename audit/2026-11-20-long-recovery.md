# Delší doladění a nižší LR u L64: kde je strop (2026-11-20 večer)

## Zadání

- Uživatel 2026-11-20 večer: „Půjdeme teď cestou 2.“ Jde o cestu 2 z návrhu v
  [2026-11-20-kl-recovery.md](2026-11-20-kl-recovery.md): delší doladění (~1500 kroků) a nižší LR u L64, abychom
  věděli, kde je strop.
- Důvod: obě nejlepší varianty QuIC měly při 500 krocích vybrané LR na dolním kraji mřížky a nejlepší krok 500.
  - Cíl příznaků: LR 3e-4, val KL 1.25.
  - Cíl KL: LR 3e-5, val KL 1.77.

## Plán (stanoveno před spuštěním)

- **Společné:**
  - 1500 kroků místo 500, warmup 5 % (75 kroků) + kosinus přes celý běh.
  - Holdout každých 50 kroků, early stopping, dávka 8, seed 0.
  - Data, start (nezávislé fity L64 / ASVD r50 z `2026-11-19-wc-high/m4_plan.json`) a kód jsou beze změny
    (`recover.py`, `recover_kl.py`, commit níže).
- **Běhy.** Každá hodnota LR je samostatný běh se samostatným exportem.

  | běh | metoda / cíl | LR |
  |---|---|---|
  | `long_feat_quic_3e-4` | QuIC L64 + b, příznaky | 3e-4 (nejlepší při 500 krocích) |
  | `long_feat_quic_1e-4` | QuIC L64 + b, příznaky | 1e-4 (krok pod krajem mřížky) |
  | `long_feat_asvd` | ASVD r50 + b, příznaky | {1e-3, 3e-3} (plató při 500 krocích) |
  | `long_kl_asvd` | ASVD r50 + b, KL | {3e-5, 1e-4} |
  | `long_kl_quic_3e-5` | QuIC L64 + b, KL | 3e-5 (nejlepší při 500 krocích) |
  | `long_kl_quic_1e-5` | QuIC L64 + b, KL | 1e-5 (krok pod krajem mřížky) |

  - Pro férovost dostane ASVD stejně dlouhý trénink a mřížku kolem svého optima. U cíle KL je to mřížka bez
    zploštělého řešení (1e-3 a výš dávalo top-1 ~0.3).
- **Výběr:** pro každou dvojici metoda × cíl nejlepší holdout přes LR.
- **Vyhodnocení M4-lite:**
  - `m4_feat/`: běhy s cílem příznaků, spustí se hned po nich, aby výsledek byl dřív;
  - `m4_kl/`: běhy s cílem KL, na konci.
  - Plné vyhodnocení včetně free-running. Párový bootstrap proti variantám s 500 kroky.
- **Odhad času** (z naměřených rychlostí, interpretace):

  | část | odhad |
  |---|---|
  | QuIC příznaky (4.5 s/krok) | 2 × ~1.9 h |
  | ASVD příznaky | ~15 min |
  | `m4_feat` | ~12 min |
  | ASVD KL (1.2 s/krok) | ~1 h |
  | QuIC KL (5.5 s/krok) | 2 × ~2.4 h |
  | `m4_kl` | ~12 min |
  | **celkem** | **≈ 10.5 h** |

- **Otázky:**
  1. Kolik přidá 3× delší trénink a nižší LR? Kde se holdout křivka zastaví?
  2. Zůstává pořadí: QuIC > ASVD, příznaky > KL?
  3. Dostane se QuIC L64 pod KL 1 a k sekvenčnímu ASVD r128 (KL 1.32, free = dataset 0.351)?

## Průběh
- **`long_feat_quic_3e-4`** (20:14–22:09, exit 0), naměřeno:
  - Holdout relL2 v krocích 500 / 1000 / 1250 / 1500: 0.430 / 0.390 / 0.384 / 0.383. Val 0.713 → 0.393.
  - Pro srovnání: běh s 500 kroky skončil na holdoutu 0.418 a val 0.428.
  - Křivka se v posledních ~250 krocích zplošťuje, ke konci kosinu už LR klesá k nule.
- Další v pořadí: `long_feat_quic_1e-4` od 22:09.
- **`long_feat_quic_1e-4`** (22:09–00:02, exit 0), naměřeno:
  - Holdout relL2 v krocích 500 / 1000 / 1500: 0.427 / 0.402 / 0.396. Val 0.408.
  - Výsledek je horší než LR 3e-4 (0.383). Pro QuIC s cílem příznaků je tedy optimum LR kolem 3e-4, už ne na kraji
    mřížky.
- **`long_feat_asvd`** (00:02–00:08, exit 0), naměřeno:
  - LR 1e-3: holdout 0.447. LR 3e-3: holdout 0.443, val 0.452, vybráno.
  - Při 500 krocích to bylo 0.488 / 0.497, takže zlepšení je ~9 %, podobné jako u QuIC (~8 %).

### M4-lite pro cíl příznaků (`long/m4_feat/`, 00:08–00:16, exit 0), naměřeno

| varianta (⌀ 6.1 % bajtů) | tf top-1 | tf KL | tf KL p95 | free = ref | free všech 7 | free = dataset |
|---|---:|---:|---:|---:|---:|---:|
| QuIC + b příznaky, 1500 kroků, 3e-4 (předreg. výběr) | 0.829 | **0.830** | 5.92 | 0.539 | 0.209 | 0.399 |
| QuIC + b příznaky, 1500 kroků, 1e-4 | 0.826 | 0.830 | 5.77 | 0.545 | 0.209 | 0.401 |
| ASVD + b příznaky, 1500 kroků, 3e-3 | 0.747 | 1.747 | 10.76 | 0.462 | 0.131 | 0.326 |
| *pro srovnání při 500 krocích: QuIC / ASVD* | 0.784 / 0.658 | 1.25 / 2.71 | 8.2 / 14.4 | 0.468 / 0.386 | 0.119 / 0.063 | 0.329 / 0.255 |
| *ASVD r128 sekvenčně (15.7 %) / r256 nezávisle (31.3 %)* | 0.780 / 0.907 | 1.32 / 0.37 | — | — | 0.172 / 0.455 | 0.351 / 0.557 |

**Bootstrap** (`long/bootstrap_feat.txt`; poměr KL a/b):

| a / b | poměr | CI přes snímky | CI přes epizody | epizody, kde je b lepší |
|---|---:|---|---|---:|
| QuIC 500 kroků / QuIC 1500 kroků | 1.50 | [1.40, 1.62] | [1.42, 1.60] | 10/10 |
| ASVD 500 kroků / ASVD 1500 kroků | 1.55 | [1.46, 1.65] | [1.48, 1.63] | 10/10 |
| ASVD 1500 kroků / QuIC 1500 kroků | 2.10 | [1.93, 2.30] | [1.94, 2.31] | 10/10 |
| QuIC 1e-4 / QuIC 3e-4 (1500 kroků) | 1.00 | [0.94, 1.07] | [0.94, 1.07] | 5/10 |

**Dílčí závěry (cíl příznaků):**

- **Otázka 1 (naměřeno):** 3× delší trénink snížil KL u obou metod ~1.5× (QuIC 1.25 → 0.83, ASVD 2.71 → 1.75).
  Relativně malé zlepšení chyby příznaků (~8 %) se v KL projevilo mnohem silněji.
  - LR 1e-4 a 3e-4 dávají stejnou KL, přestože se na holdoutu příznaků liší.
  - Holdout příznaků se v posledních ~250 krocích zplošťuje, při konci kosinu.
  - *Interpretace:* strop ještě nemusí být dosažen. Další krok by bylo delší doladění se stejným LR, ale přínos na
    holdoutu klesá.
- **Otázka 2 (naměřeno):** pořadí zůstává, QuIC má 2.1× nižší KL než ASVD (10/10 epizod).
- **Otázka 3 (naměřeno):** QuIC L64 + b (6.1 % bajtů) má poprvé KL pod 1 (0.83). Je lepší než sekvenční ASVD r128
  se 2.6× víc bajty (KL 1.32, free = dataset 0.351 proti 0.399).
  - Free všech 7 tokenů je 0.209, free = dataset 0.40.
  - Reference má 0.84, nezávislé ASVD r256 (31 % bajtů) 0.56. Do použitelnosti zbývá ještě kus.
- **`long_kl_asvd`** (00:16–01:12, exit 0), naměřeno:
  - LR 3e-5: krok 1200, holdout KL 4.25, val 3.85, top-1 0.54.
  - LR 1e-4 (vybráno): krok 1250, holdout 2.96, val 3.00, top-1 0.62. Při 500 krocích to bylo 3.73–3.87.
  - Silné přeučení: train KL na konci je 0.026 proti holdoutu ~3. Early stopping zastavil v kroku 1250, ne na konci.
  - Zploštělé řešení se při těchto LR neobjevilo.
- **`long_kl_quic_3e-5`** (01:12–03:31, exit 0), naměřeno:
  - Krok 1350, holdout KL 5.77 → 1.35, val (dávkově) 6.03 → 1.68, top-1 0.73. Při 500 krocích: holdout 1.71,
    val 1.77.
  - Holdout v krocích 250 / 500 / 750 / 1000 / 1250 / 1500: 1.92 / 1.98 / 1.62 / 1.44 / 1.39 / 1.37.
  - Extrémní přeučení: train KL na konci 0.0075.
  - Val se zlepšila jen málo (1.77 → 1.68), holdout víc (1.71 → 1.35). *Interpretace:* holdout (4 epizody) se
    early stoppingem a volbou LR částečně „spotřebovává“, val je nestranný odhad.
- **`long_kl_quic_1e-5`** (03:31–05:49, exit 0), naměřeno:
  - Krok 1150, holdout 1.52, val 1.78, top-1 0.72, train KL na konci 0.010.
  - Horší než 3e-5 (holdout 1.35), takže pro QuIC s cílem KL je vybráno 3e-5 a optimum LR už neleží na kraji mřížky.

### M4-lite pro cíl KL (`long/m4_kl/`, 05:49–05:57, exit 0; celá fronta `all done 05:57`), naměřeno

| varianta (⌀ 6.1 % bajtů) | tf top-1 | tf KL | tf KL p95 | free = ref | free všech 7 | free = dataset |
|---|---:|---:|---:|---:|---:|---:|
| ASVD + b KL, 1500 kroků, 1e-4 (předreg. výběr) | 0.614 | 3.00 | 13.7 | 0.360 | 0.022 | 0.229 |
| QuIC + b KL, 1500 kroků, 3e-5 (předreg. výběr) | 0.732 | 1.69 | 10.3 | 0.431 | 0.056 | 0.291 |
| QuIC + b KL, 1500 kroků, 1e-5 | 0.724 | 1.78 | 10.3 | 0.439 | 0.082 | 0.304 |

**Bootstrap** (`long/bootstrap_kl.txt`; poměr KL a/b):

| a / b | poměr | CI přes snímky | CI přes epizody | epizody, kde je b lepší |
|---|---:|---|---|---:|
| ASVD KL / QuIC KL (1500 kroků) | 1.78 | [1.65, 1.92] | [1.63, 1.93] | 10/10 |
| QuIC KL / QuIC příznaky (1500 kroků) | 2.03 | [1.83, 2.27] | [1.78, 2.38] | 10/10 |
| ASVD KL / ASVD příznaky (1500 kroků) | 1.72 | [1.56, 1.89] | [1.49, 2.01] | 10/10 |
| QuIC KL 500 kroků / 1500 kroků | 1.05 | [0.98, 1.12] | [0.98, 1.12] | 6/10 |

## Závěry (2026-11-21)

1. **Delší trénink pomáhá jen s cílem příznaků (naměřeno).**
   - Cíl příznaků: KL ~1.5× nižší u obou metod (QuIC 1.25 → 0.83, ASVD 2.71 → 1.75).
   - Cíl KL: QuIC beze změny (1.77 → 1.69, CI přes 1). ASVD 3.8 → 3.0, ale jen díky LR, při kterém nevzniká zploštělé
     řešení.
   - *Interpretace:* cíl KL se extrémně přeučuje (train KL 0.007–0.03 proti val ~1.7–3). Je to slepá ulička; jeho
     strop je kolem KL 1.7 u QuIC L64.
2. **Pořadí platí všude (naměřeno).**
   - QuIC > ASVD při stejných bajtech: 2.1× u cíle příznaků, 1.8× u cíle KL, vždy 10/10 epizod.
   - Cíl příznaků > cíl KL: 2.0× u QuIC, 1.7× u ASVD.
3. **Nejlepší výsledek:** QuIC L64 + b s cílem příznaků a 1500 kroky. KL 0.83, top-1 0.83, free všech 7 0.21,
   free = dataset 0.40, při 6.1 % bajtů skupiny.
   - Je lepší než sekvenční ASVD r128 (15.7 %: KL 1.32, free = dataset 0.35).
   - Pořád je horší než nezávislé ASVD r256 (31 %: KL 0.37, free = dataset 0.56) a reference (0.84).
4. **LR:** optima jsou uvnitř mřížek, kromě ASVD s cílem příznaků, kde je plató mezi 1e-3 a 3e-3. Jediné otevřené
   omezení je počet kroků u cíle příznaků: holdout se na konci zplošťuje, ale konec kosinu to maskuje.
5. **Návrh dalšího postupu** (čeká na rozhodnutí uživatele):
   - QuIC L128 + b s cílem příznaků, 1500 kroků, a stejně doladěné ASVD r99. Odhad ~2.5 h pro QuIC.
     *Odhad, neměřeno:* KL by mohla klesnout pod ~0.4, tedy k úrovni ASVD r256 při 12 % bajtů.
   - Volitelně ověřit strop L64 během 3000 kroků.
   - Cíl KL dál nesledovat.
