# Skutečná komprese (budoucí plán)

Stav: **plánováno, neprovedeno.** Zapsáno 2026-11-26 podle pokynu uživatele.

Spouštěcí podmínka: plán se otevře až po vyhodnocení aktuální offline komprese vah (M4-lite běhů L128/L256 ×
1500/3000/6000 a ASVD, viz [audit/2026-11-23-l128-l256-plan.md](../audit/2026-11-23-l128-l256-plan.md)). Podle
výsledků se rozhodne, který kandidát je nejslibnější a zda má skutečná komprese smysl.

## Výchozí stav a úvahy (2026-11-26)

V tomto oddílu odlišuji naměřené hodnoty od interpretací.

- **Naměřeno (offline M4-lite, 268 val snímků, free = dataset = shoda greedy tokenů s datasetem):**
  - reference 0.84;
  - nezávislé ASVD r256 (31 % bajtů skupiny MLP DINOv2) 0.56;
  - QuIC L64 po doladění b (6.1 % bajtů) 0.40;
  - L128/L256 zatím nevyhodnoceno.
- **Free není SR.** Reference má free = dataset 0.84, ale úspěšnost OpenVLA na LIBERO-10 je podle článku OpenVLA asi
  54 %. Převod free → SR jsme neměřili. Kritérium plánu je propad SR ≤ 5 p. b.
- **Pracovní práh (návrh, neověřeno):** kandidát na skutečné nasazení musí mít free = dataset ≳ 0.80 a tf KL ≲ 0.1.
- **Paměťová hranice:**
  - MLP vrstvy DINOv2 tvoří 2.67 % parametrů, tedy asi 0.4 GB z ~15 GB v BF16. I dokonalá komprese ušetří jen ~2 %
    VRAM.
  - Smysluplná úspora je až v LLM (89 % parametrů). Vrstvy LLM se ale komprimují hůř: `down_proj` potřebuje
    i s ASVD 69 % bajtů pro relL2 0.33.
- **Konkurence:** 4bitová kvantizace (≈ 25 % bajtů). Podle článku OpenVLA má prakticky stejnou úspěšnost a nic se
  za běhu nerozbaluje. Skutečná komprese QuIC se vyplatí jen pod touto hranicí při kvalitě blízké referenci, nebo
  v kombinaci s kvantizací.
- **Latence:** OpenVLA volá LLM 7× na akci, rozbalování po vrstvách se bez cache opakuje při každém tokenu.
  Čas rozbalení vrstvy velikosti LLM jsme neměřili.

## Větev A: spojení s MoE (podle uživatele nejslibnější)

1. **Komprimovaní experti v modelu MoE:**
   - neaktivní experti zůstávají v kompaktní podobě (θ, σ, permutace), rozbaluje se jen expert vybraný routerem;
   - jde o obdobu odkládání expertů, ale místo přenosu z CPU se expert rozbalí;
   - riziko: router mění experty po tokenech, bude nutné cachovat často používané experty;
   - OpenVLA je hustý model, tato varianta proto vyžaduje VLA s architekturou MoE.
2. **Experti jako levné QuIC odchylky (rotace θ) nad sdíleným komprimovaným základem** (QuIC vznikl jako PEFT
   adaptér):
   - expert stojí málo bajtů;
   - výběr experta podle úlohy nebo epizody, ne podle tokenu, znamená rozbalení jednou na epizodu, latence je pak
     zanedbatelná;
   - hypotéza, neověřeno.
3. Před spuštěním upřesnit: architekturu (hustý OpenVLA + experti vs model MoE), granularitu směrování (token /
   úloha / epizoda), metriky (VRAM, latence akce, SR) a předem stanovené kritérium úspěchu.

## Větev B: rozbalování vrstev za běhu

Vychází z oddílu 12 [implementation-plan.md](implementation-plan.md): rozbalení těsně před použitím a výpočet ve
faktorizované podobě.

1. **Kalibrace free → SR:** rollouty LIBERO pro 2–3 varianty s různým free (reference, nejlepší QuIC, ASVD r256).
   Odhad jednotky GPU hodin na Leonardu. Výsledek je skutečná hranice použitelnosti místo odhadu 0.80.
2. **Mikrobenchmark rozbalení:** čas a paměť rozbalení jedné vrstvy velikosti LLM (4096×4096, L = 64/128) na GPU.
   Z toho odhad latence na akci (7 volání LLM) a vliv cache v rámci akce.
3. **Pilot na skupině vrstev LLM proti 4bitové kvantizaci při stejných bajtech:** rozhodne, zda má skutečná
   komprese smysl (QuIC musí být lepší pod ~25 % bajtů nebo kombinovatelný s kvantizací).

Body B1 a B3 jsou mimo aktuálně odsouhlasený plán. Před spuštěním je potvrdí uživatel.
