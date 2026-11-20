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
