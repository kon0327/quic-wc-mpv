# Audit práce na QuIC-WC

Podle požadavku uživatele z 1. 10. 2026 se zde ukládají změny, podstatná zjištění, chyby a výsledky ověření jako Markdown nebo textové soubory. Pravidlo je zachycené i v kořenovém `AGENTS.md` pro další práci v projektu.

Jeden záznam může pokrývat související kroky jednoho úkolu. Názvy používat ve tvaru `YYYY-MM-DD-tema.md`; další úkol stejného dne rozlišit tématem nebo pořadím. Existující záznamy zachovávat a navazující opravy datovat. Zpětně doplněný záznam výslovně označit jako retrospektivní.

Každý záznam podle potřeby obsahuje:

- zadání a rozsah práce;
- vytvořené nebo změněné soubory a důvod změn;
- zjištění a podklad, ze kterého vycházejí;
- chyby a neúspěšné pokusy, nápravu a konečný stav;
- provedené ověření, výsledky a odkazy na reporty;
- otevřené body a omezení.

## Záznamy

- [Analýza a plán implementace](2026-10-01-implementation-plan.md) — retrospektivní audit prvního úkolu.
- [Příprava a ověření GPU prostředí](2026-10-01-gpu-environment.md) — retrospektivní audit prostředí a chyb nalezených při jeho přípravě.
- [Zavedení auditování](2026-10-01-audit-convention.md) — zavedení pravidla a doplnění předchozích záznamů.
- [Analýza projektu pro paměť agenta](2026-11-12-agent-memory.md) — read-only analýza, paměť mimo repozitář.
- [Matematické jádro M1 a první pilot](2026-11-12-m1-core-pilot.md) — implementace `src/quic_wc`, testy, pilot na DINOv2 fc1 (LIBERO-10), chyba cache ASVD a její oprava, test posunu domény.
- [Export BF16, brána M3, optimalizace a pilot na čtyřech vrstvách](2026-11-12-bf16-gate-optim-multilayer.md) — formát v2, nová brána M3, LR škálovaný hloubkou, kalibrace z celého modelu, DINOv2/SigLIP/Llama q_proj a down_proj.
- [Compound řády proti prostým blokům](2026-11-16-compound-orders.md) — rozhodovací experiment K=[1,2] vs K=[1] (stejné bajty i stejný výpočet) a K=[1,2,3] před M4-lite.
- [M4-lite](2026-11-18-m4-lite.md) — komprimované vrstvy v celém OpenVLA: akční tokeny, KL logitů, in-situ chyba vrstvy; QuIC-WC vs ASVD.
- [Skupina MLP DINOv2](2026-11-18-group-dinov2-mlp.md) — 48 MLP vrstev DINOv2: při 1–3 % bajtů kolaps obou metod (KL 10–15), KL 14–32× nadaditivní; po vrstvách QuIC-WC potřebuje při stejné relL2 o 36–72 % méně bajtů než ASVD.
- [Sekvenční kalibrace MLP DINOv2](2026-11-19-sequential-calibration.md) — postupná kalibrace s cílem výstupu nezměněného modelu; posun vstupů −1/3, při L16 KL 12.3 → 10.2 (stále kolaps); při ASVD r128/r256 KL 1.7–2× nižší (10/10 epizod).
- [Sonda rozpočtu skupiny](2026-11-19-budget-probe.md) — nezávislé ASVD rank 32–512 na 48 vrstvách: použitelnost až při 31–63 % bajtů; sekvenční ASVD r256 KL 0.37 → 0.22, r128 2.69 → 1.32; opravená chyba sdílené cache ASVD v `m4_lite`.
- [Tandem a doladění, fáze 1](2026-11-19-tandem-recovery.md) — doladění všech θ/σ/bias na příznaky DINOv2: KL skupiny L16 12.3 → 4.2, izolované vrstvy 2.4–8.5×; tandem s adaptérem QuIC-PEFT horší než b, na skupině KL zhoršuje; MSE příznaků je nespolehlivý cíl.
- [QuIC-WC L64/L128 na skupině, fáze 2](2026-11-19-wc-high.md) — nezávislé fity 46 vrstev: QuIC vede nad ASVD stejných bajtů, KL 6.04 vs 9.57 (L64) a 1.81 vs 4.32 (L128), 10/10 epizod, 46/46 vrstev; L128 (12 % bajtů) lepší než ASVD r128 (16 %), stále nepoužitelné.
- [Doladění na KL, QuIC L64 vs ASVD](2026-11-20-kl-recovery.md) — doladění 46 vrstev na KL akčních tokenů celého OpenVLA (zmrazené LLM); QuIC vede nad stejně doladěným ASVD 2.2× v KL (oba cíle, 10/10 epizod); cíl MSE příznaků lepší než cíl KL (1.4×); QuIC L64 + b příznaky KL 1.25 je lepší než QuIC L128 bez doladění (1.81) i ASVD r128 (2.69).
- [Delší doladění L64](2026-11-20-long-recovery.md) — 1500 kroků a nižší LR, QuIC i ASVD, cíl příznaků i KL; delší trénink snížil KL ~1.5× jen u cíle příznaků; QuIC L64 KL 0.83, top-1 0.83, free = dataset 0.40 (lepší než sekvenční ASVD r128); cíl KL se přeučuje, strop ~1.7; QuIC > ASVD 1.8–2.1×.
- [Plán L128/L256 na Leonardu](2026-11-23-l128-l256-plan.md) — QuIC L128 a L256 doladěné na příznaky, 1500/3000/6000 kroků, reference ASVD r256; cíl KL opuštěn; čeká na pokyny ke spuštění na Leonardo Booster (nespuštěno).
