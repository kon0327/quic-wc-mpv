# Tandem a doladění na výstup: fáze 1, nízký rozpočet L8 a L16 (2026-11-19)

## Zadání

- Uživatel 2026-11-19 večer:
  - nejdřív vyzkoušet tandem s adaptéry a změřit jeho dopad na izolované vrstvě i na skupině, s nízkým rozpočtem
    L8 a L16;
  - potom nezávisle drahé rozpočty WC (L64, L128);
  - nakonec obojí vyhodnotit.
- Tento audit pokrývá fázi 1. Plán experimentu: [tandem-recovery-plan.md](../instructions/tandem-recovery-plan.md).

## Implementace (provedeno)

- **`src/quic_wc/pilot/recover.py`:** doladění skupiny nebo jedné vrstvy na výstupní patch tokeny DINOv2 (cíl 1
  plánu), `train` a `plan`.
  - Režimy:
    - `none`: jen metriky inicializace;
    - `a`: σ a bias;
    - `b`: θ, σ a bias;
    - `c`: zamrazené WC + adaptér.
  - Uložené veličiny WC jsou v BF16. Trénuje se FP32 master kopie se zaokrouhlením na BF16 v dopředném průchodu
    (straight-through), takže vyhodnocovaný artefakt = natrénovaný model. Export to bitově ověřuje.
  - Vybírá se LR a krok (early stopping) podle 4 oddělených trénovacích epizod (každá 10. z 40; epizody 1, 101, 219,
    314; 123 snímků). Trénuje se na 995 snímcích, 268 validačních se jen reportuje.
- **`src/quic_wc/pilot/tandem.py`:** adaptér QuIC-PEFT (`CompoundOperator`, výstupní rotace) importovaný
  z `quic-petf-mpv` (commit `f1e71f6`, `adapter.py` čistý).
  - Konfigurace jako v experimentech QuIC-PEFT: řády [1, 2], 8 bloků, největší možná báze.
  - Nasazení je sloučená váha `R·W_wc`, bias beze změny, jak to dělá QuIC-PEFT.
  - Adaptér se ukládá ve float32, tedy v konstrukčním dtype QuIC-PEFT.
  - **Bajty adaptéru (výpočet):**
    - fc1 (výstup 4096): báze 31, 8 × 465 = 3720 parametrů = 14 880 B, tj. +0.18 % husté vrstvy (+10.9 % L16, +20 %
      L8);
    - fc2 (výstup 1024): báze 15, 840 parametrů = 3 360 B (+2.5 % L16).
- **`m4_lite`:** nový druh náhrady `tandem` (sloučená váha).
- **Testy `tests/test_recover.py`** (7):
  - identita s nasazenou vrstvou při inicializaci (a, b, c);
  - gradient jen do zvolených parametrů;
  - export a znovunačtení po tréninku;
  - STE;
  - zachování singulárních hodnot rotací;
  - `Swap` s tandemem;
  - oddělení epizod.
  - `tests/test_recover.py tests/test_m4_lite.py` → 11 passed.
- **Smoke testy:**
  - b17.fc1, režim b, 20 kroků: relL2 příznaků na odložených epizodách 0.266 → 0.228, 5 s;
  - celá skupina L16, režim b, 10 kroků: 1.04 → 0.91, 1.2 s/krok, 20.9 GB GPU bez checkpointingu.

## Plán fáze 1 (stanoveno před spuštěním)

- **Izolované vrstvy:**
  - b17.fc1, nejcitlivější vrstva skupiny (jednovrstvá KL 0.082 při L16);
  - b17.fc2, stejný blok, druhý typ vrstvy.
  - Inicializace: nezávislé fity L8 a L16 z 18. 11.
  - Režimy none, a, b, c; mřížka LR {3e-4, 1e-3, 3e-3, 1e-2}; 500 kroků; batch 8.
- **Skupina** (46 použitých vrstev, blok 23 zamrazený a bez vlivu):
  - inicializace: nezávislé L16, nezávislé L8 a sekvenční L16 (`seq:quic_out`);
  - režimy none, a, b, c; 500 kroků;
  - mřížka LR (4 hodnoty) jen u nezávislého L16, zvolený LR daného režimu se pak použije pro L8 a sekvenční L16
    (úspora času);
  - režim b s checkpointingem stupňů (4 segmenty).
- **Vyhodnocení M4-lite:**
  - izolované vrstvy jen teacher forcing (`tf_only`: tf KL, top-1);
  - skupina úplně (greedy + tf).
- **Kritéria (z plánu):**
  - doladění je přínosné, když a nebo b sníží KL skupiny proti variantě 0 aspoň 2×;
  - tandem c je přínosný, když proti lepší z variant b a b+ sníží KL o ≥ 20 % při stejných bajtech.
- **Odchylky od plánu:**
  1. b+ (WC s větším L, aby bajty odpovídaly c) se fituje jen tehdy, když c porazí b aspoň o 20 %. Varianta b má
     méně bajtů než c, a pokud c neporazí ani b, nemůže porazit ani b+.
  2. Nejdřív jen cíl 1 (příznaky DINOv2). Cíl 2 (KL přes LLM) se zařadí, pokud cíl 1 nesníží KL ve vyhodnocení
     aspoň o řád.
  3. Mřížka LR má 4 hodnoty místo 3.
- **Běh:** `artifacts/pilot/2026-11-19-tandem/run_phase1.sh`, log `run_phase1.log`.

## Průběh a výsledky

### Doladění na příznaky DINOv2 (provedeno 16:35–19:48)

- Všechny běhy skončily `exit 0`. Tabulka všech běhů je v `artifacts/pilot/2026-11-19-tandem/features_summary.md`.
- Metrika: relL2 výstupních patch tokenů DINOv2 proti nezměněnému featurizeru na 268 validačních snímcích. Výběr LR
  a kroku se dělal na odložených epizodách.

| | výchozí (0) | a: σ + bias | b: θ + σ + bias | c: tandem |
|---|---:|---:|---:|---:|
| b17 fc1 L8 | 0.316 | 0.250 | **0.200** | 0.267 |
| b17 fc2 L8 | 0.245 | 0.232 | **0.210** | 0.242 |
| b17 fc1 L16 | 0.277 | 0.222 | **0.170** | 0.247 |
| b17 fc2 L16 | 0.213 | 0.204 | **0.183** | 0.211 |
| skupina L8 | 1.134 | 0.762 | **0.624** | 0.736 |
| skupina L16 | 1.040 | 0.684 | **0.538** | 0.673 |
| skupina sekvenční L16 | 0.762 | 0.638 | **0.542** | 0.634 |

- **Trénované parametry** (skupina L16):
  - a: 165 tis.;
  - b: 3.07 mil., tedy celý obsah WC, bez přidaných bajtů;
  - c: 105 tis. parametrů adaptéru, které přidávají bajty.
- **Volba LR:**
  - a a c na skupině volí horní okraj mřížky (0.01) a nejlepší je poslední krok, takže jsou spíš nedotrénované;
  - b na skupině volí 3e-3, uvnitř mřížky;
  - izolované a a b volí 0.01.
- **Pozorování (měření):**
  - Pořadí je všude b > a ≳ c.
  - Tandem c je na izolovaných vrstvách slabší než a. Na skupině je s a srovnatelný: 0.673 proti 0.684 při L16
    a 0.736 proti 0.762 při L8.
  - Po plném doladění b na výchozím bodu skoro nezáleží: nezávislé L16 dá 0.538, sekvenční L16 0.542. Doladěné L8
    (0.624) je lepší než samotná sekvenční kalibrace L16 (0.762).
- **Podle předem stanoveného pravidla se b+ nespouští:** c neporazilo b v žádném bodě, přestože má víc bajtů.
  Definitivní rozhodnutí je ale podle KL v M4-lite.
- **Interpretace (není měření):**
  - Chyba příznaků skupiny zůstává ~0.54 i po doladění, takže se skupina nejspíš bude dál chovat jako kolaps.
  - Kalibraci vztahu mezi chybou příznaků a KL dá až M4-lite.

### Vyhodnocení M4-lite

- Běží od 19:48: nejdřív izolované vrstvy (`tf_only`), pak skupina.

- **První start** (16:17) okamžitě skončil: skript nevytvořil adresáře `iso/` a `group/` pro logy. Doplněno `mkdir`,
  znovu spuštěno 16:20.
- **Pomalý tandem (16:30):** režim c na jedné vrstvě trval 0.27 s na krok proti 0.036 s u režimu b. Na skupině by to
  dalo ~11 s na krok, tedy ~6 h jen na mřížku LR při L16.
  - Příčina (profiler): `CompoundOperator.forward` z QuIC-PEFT násobí každý řádek váhy vektorem krát matice a matice
    rozkopíruje na všech 1024 řádků.
  - Oprava: `tandem.rotate_weight` počítá stejnou rotaci jako jedno dávkové `bmm` na řád compound.
    - Rychlost: 0.147 → 0.011 s na dopředný a zpětný průchod (4096 × 1024).
    - Shoda s původním forwardem: max. abs. rozdíl 7e-6. Test `test_rotate_weight_matches_upstream_adapter_forward`.
  - Běh jsem zastavil (exit 144, rozpracovaný `iso/L8_fc2_a` smazán). Běh `iso/L8_fc1_c`, natrénovaný ještě
    pomalou cestou, jsem přesunul do `superseded/`; jeho výsledek (val 0.316 → 0.267) je jen informativní.
  - Znovu spuštěno, hotové běhy `none`, `a` a `b` se přeskakují.
- **GPU sdílené:** při novém startu bylo obsazeno ~13 GB jiným procesem (pytest z prostředí `ovlab-tester`, ne můj).
  Režim b na skupině potřeboval bez checkpointingu 20.9 GB, takže hrozí OOM. Checkpointing (4 segmenty) je zapnutý.
- **Zpomalení režimu b na skupině** (`group/L16_b`):
  - Krok trval 1.2 s v samostatném smoke testu, 2.2 s při sdílení GPU s cizím procesem (23.9 GB obsazeno), od
    ~18:15 ~15 s.
  - V 18:33 už cizí proces neběžel, GPU bylo vytížené na 100 % mým procesem a obsazeno 22.9 GB.
  - Pravděpodobná příčina (neověřeno): přetečení VRAM během sdílení a odsunutí paměti do systémové RAM (WDDM/WSL),
    které přetrvává.
  - Běh nechávám doběhnout, protože výsledky 4 LR jsou jen v paměti procesu. Další běhy jsou nové procesy.

#### Izolované vrstvy (M4-lite `tf_only`, provedeno 19:48–20:13, exit 0)

- Zdroj: `m4_iso/results.{json,md}`. Reference na konci má KL 0.

| | bajty (0/a/b → c) | KL 0 | KL a | KL b | KL c | lokální relL2 0 → b |
|---|---|---:|---:|---:|---:|---|
| b17 fc1 L8 | 0.0087 → 0.0105 | 0.1377 | 0.0564 | **0.0205** | 0.0653 | 0.693 → 0.918 |
| b17 fc2 L8 | 0.0080 → 0.0084 | 0.0508 | 0.0392 | **0.0181** | 0.0485 | 0.644 → 0.702 |
| b17 fc1 L16 | 0.0163 → 0.0180 | 0.0815 | 0.0358 | **0.0096** | 0.0437 | 0.595 → 0.836 |
| b17 fc2 L16 | 0.0155 → 0.0159 | 0.0319 | 0.0255 | **0.0134** | 0.0314 | 0.576 → 0.636 |

- **Měření:**
  - Doladění b snižuje KL 2.4–8.5×, na fc1 6.7–8.5×.
  - b17 fc1 při L16 se dostává pod pracovní práh jedné vrstvy (0.0096 ≤ 0.01).
  - b při L8 (0.87 % bajtů) je lepší než nedoladěné L16, a to u obou vrstev.
  - Tandem c snižuje KL nejvýš 2.1× (fc1) a na fc2 prakticky vůbec. Je horší než a i b, přestože přidává bajty.
- **Lokální relL2 vrstvy se po doladění zhoršuje, a KL přesto klesá** (např. 0.595 → 0.836 při KL 0.082 → 0.0096).
  - Interpretace: doladění přesouvá chybu do směrů, které výstup DINOv2 (a model) nevidí.
  - Lokální relL2 proti W tedy není dobrý cíl fitu ani metrika kvality.

#### Skupina (M4-lite úplné, provedeno 20:13–21:21, exit 0)

- Zdroj: `m4_group/results.{json,md}`. Reference na konci má KL 0. Výchozí varianty (0) reprodukují dřívější běhy:
  L16 12.337, L8 15.463, sekvenční L16 10.183.

| varianta | bajty ⌀ | chyba příznaků (val) | tf KL | tf top-1 | free shoda | free = dataset |
|---|---:|---:|---:|---:|---:|---:|
| L16 · 0 | 0.0159 | 1.040 | 12.34 | 0.267 | 0.230 | 0.169 |
| L16 · a | 0.0159 | 0.684 | 13.31 | 0.151 | 0.130 | 0.080 |
| **L16 · b** | 0.0159 | 0.538 | **4.21** | 0.558 | 0.353 | 0.222 |
| L16 · c | 0.0169 | 0.673 | 13.89 | 0.130 | 0.106 | 0.070 |
| L8 · 0 | 0.0084 | 1.134 | 15.46 | 0.127 | 0.111 | 0.092 |
| L8 · a | 0.0084 | 0.762 | 14.03 | 0.010 | 0.012 | 0.009 |
| **L8 · b** | 0.0084 | 0.624 | **10.72** | 0.270 | 0.210 | 0.134 |
| L8 · c | 0.0094 | 0.736 | 14.84 | 0.017 | 0.015 | 0.013 |
| seq L16 · 0 | 0.0159 | 0.762 | 10.18 | 0.316 | 0.245 | 0.149 |
| seq L16 · a | 0.0159 | 0.638 | 9.92 | 0.278 | 0.212 | 0.129 |
| **seq L16 · b** | 0.0159 | 0.542 | **4.23** | 0.547 | 0.327 | 0.201 |
| seq L16 · c | 0.0169 | 0.634 | 9.52 | 0.303 | 0.231 | 0.135 |
| reference | 1 | 0 | 0 | 1 | 1 | 0.836 |

#### Kalibrace chyby příznaků proti KL (ASVD ze sondy rozpočtu, bez doladění)

- Skript `feature_vs_kl.py` → `feature_vs_kl.json`. Měří chybu příznaků na stejných 268 snímcích; KL je z `m4/`
  sondy.

| ASVD | chyba příznaků | tf KL |
|---|---:|---:|
| r32 | 1.054 | 11.88 |
| r64 | 0.802 | 7.36 |
| r128 | 0.588 | 2.69 |
| r256 | 0.400 | 0.369 |
| r512 | 0.231 | 0.023 |

### Závěr fáze 1

- **Kritérium 1 (doladění ≥ 2×):**
  - Splněno jen režimem b na skupině L16: KL 12.34 → 4.21 (2.9×), ze sekvenčního 10.18 → 4.23 (2.4×). Pro L8 platí
    15.46 → 10.72 (1.4×), to kritérium nesplňuje.
  - Na izolovaných vrstvách b snižuje KL 2.4–8.5×.
- **Kritérium 2 (tandem c ≥ 20 % lepší než b a b+):** nesplněno, a to všude.
  - Na izolovaných vrstvách: c snižuje KL nejvýš 2.1×, b 2.4–8.5×.
  - Na skupině: c zhoršuje KL při L16 (13.89 proti 12.34) i při L8 (14.84 proti 15.46 s free shodou 1.5 %).
    U sekvenčního L16 je to 9.52 proti 10.18.
  - b+ se podle předem stanoveného pravidla nefituje. **Tandem s adaptérem QuIC-PEFT se v této podobě nevyplácí.**
- **Cíl 1 (MSE příznaků) je při skupinové kompresi nespolehlivý, a to už je měření:**
  - Režimy a a c snižují chybu příznaků o 35 % a KL přitom zhoršují.
  - Při stejné chybě příznaků má ASVD řádově nižší KL než doladěné varianty: r128 má chybu 0.588 a KL 2.7, a/c mají
    chybu 0.67–0.68 a KL 13–14.
  - Interpretace: doladění na relativní MSE snižuje energii chyby ve směrech s velkým rozptylem příznaků. Pro LLM
    jsou zřejmě důležité jiné směry. Chyba „typu ASVD“ (oříznutí slabých směrů) je pro model méně škodlivá.
- **Lokální relL2 vrstvy po doladění roste a KL přesto klesá:** relL2 proti původní W není vhodná metrika kvality
  ani cíl fitu.
- **Doporučení (interpretace):** pokud pokračovat v doladění, pak:
  - s cílem 2 (KL na akčních tokenech přes zamrazené LLM), nebo
  - aspoň s cílem na výstupu projektoru, který spojuje DINOv2 se SigLIP.
  - Optimalizovat režim b (všechny parametry WC); adaptér nepřidávat.

## Ověření (provedeno)

- `pytest -q` → 92 passed (2026-11-19 večer, po všech změnách `recover.py`, `tandem.py` a `m4_lite.py`).
- Kontroly v bězích:
  - export každé doladěné vrstvy bitově ověřen proti natrénované vrstvě;
  - reference na konci M4-lite má KL 0;
  - výchozí varianty reprodukují dřívější KL.
