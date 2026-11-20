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
