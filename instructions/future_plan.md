# Budoucí plán: vyhodnocení v LIBERO, doladění na úlohu a skutečná komprese

Stav: **plánováno, neprovedeno.** Zapsáno 2026-11-26 podle pokynu uživatele.

Soubor vznikl jako `true_compression.md`. 2026-11-26 byl přejmenován na `future_plan.md` (pokyn uživatele) a doplněn
o oddíly „Vyhodnocení v LIBERO“ a „Doladění na úlohu“.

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

## Vyhodnocení v LIBERO (rozhodnutí uživatele 2026-11-26)

Komprimovaný model je `openvla/openvla-7b-finetuned-libero-10`: doladění LoRA je sloučené do vah, tentýž checkpoint
používají současné běhy. Podle článku OpenVLA má SR na LIBERO-10 (Long) asi 54 %, na Spatial 84.7 %, Object 88.4 % a
Goal 79.2 %.

1. **LIBERO-10 s větším vzorkem:**
   - při SR ~54 % je směrodatná chyba na 500 epizod (10 úloh × 50) ~2.2 p. b.;
   - rozlišení propadu 5 p. b. vyžaduje aspoň celou sadu 500 epizod na variantu, raději víc (např. více seedů);
   - párové porovnání se stejnými seedy a počátečními stavy jako u reference.
2. **Paralelně odlehčený scénář LIBERO-Spatial a/nebo LIBERO-Object:**
   - vysoké SR reference → propad způsobený kompresí je lépe vidět;
   - komprese (fity a doladění) i vyhodnocení se trénují souběžně s LIBERO-10;
   - zdroj: příslušné checkpointy `openvla-7b-finetuned-libero-spatial` / `-object` a vlastní kalibrační data
     z jejich datasetů.
3. **Varianty k vyhodnocení:** reference, nejlepší kandidáti QuIC z offline M4-lite a ASVD se stejnými bajty.
   Výsledek je zároveň kalibrace free → SR (bod B1 níže).
4. Před spuštěním upřesnit: počet epizod a seedů, výběr sady (Spatial, Object, nebo obě) a rozpočet GPU hodin na
   Leonardu.

## Doladění na úlohu po kompresi (rozhodnutí uživatele 2026-11-26)

Dnešní doladění b optimalizuje shodu příznaků DINOv2 s nekomprimovaným modelem. Nová varianta: komprimovaný základ
zůstane zmrazený a doladí se malý adaptér přímo na akčních tokenech LIBERO (obdoba QLoRA).

1. **LoRA** jako standardní baseline.
2. **QuIC PEFT** z paralelního projektu uživatele (podle uživatele zatím slibný). Jádro: `kon0327/quic-peft-vla`,
   integrace do OpenVLA: `kon0327/openvla-quic`. Pozor: konvence Cayleyho transformace je tam opačná (θ → −θ).
3. Porovnání při stejném počtu trénovatelných parametrů a kroků, vyhodnocení SR v LIBERO (oddíl výše).
   Otázky:
   - o kolik doladění na úlohu zmenší propad SR proti doladění na příznaky;
   - zda QuIC PEFT překoná LoRA.
4. Před spuštěním upřesnit: na kterou kompresi adaptér navázat (nejlepší kandidát), ve kterých vrstvách, rozpočet
   kroků a předem stanovené kritérium.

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
   Výsledek je skutečná hranice použitelnosti místo odhadu 0.80. Provede se v rámci oddílu „Vyhodnocení v LIBERO“
   (větší vzorek, souběžně Spatial/Object). Původní odhad „jednotky GPU hodin“ platil pro menší vzorek.
2. **Mikrobenchmark rozbalení:** čas a paměť rozbalení jedné vrstvy velikosti LLM (4096×4096, L = 64/128) na GPU.
   Z toho odhad latence na akci (7 volání LLM) a vliv cache v rámci akce.
3. **Pilot na skupině vrstev LLM proti 4bitové kvantizaci při stejných bajtech:** rozhodne, zda má skutečná
   komprese smysl (QuIC musí být lepší pod ~25 % bajtů nebo kombinovatelný s kvantizací).

Body B1 a B3 jsou mimo aktuálně odsouhlasený plán. Před spuštěním je potvrdí uživatel.
