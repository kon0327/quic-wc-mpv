# QuIC-WC na Leonardo Booster

Skripty pro fity QuIC-WC, doladění (`recover.py`) a M4-lite na CINECA Leonardo Booster. Obecná pravidla clusteru
(připojení, QoS, kontejnery) popisuje `/home/kony/dissertation/EuroHPC/agents/LEONARDO_AGENT_GUIDE.md`. Plán
experimentu: `audit/2026-11-23-l128-l256-plan.md`.

## Rozložení `$Q = /leonardo_work/AIFAC_P02_1601/jkonecny/quic-wc`

| cesta | obsah |
|---|---|
| `images/quic-wc.sif(.sha256)` | vlastní image: klon ověřeného `openvla-quic.sif` (SHA `92ef01b8…`) + tensorflow-datasets 4.9.3 + flash-attn 2.5.5 (`build.sh`) |
| `code/<id>/` | snímek kódu (`src`, `configs`, `external/openvla`, `deploy`), `<id>` = git SHA [+ `-dirty-<hash>`] (`upload-code.sh`) |
| `deploy/` | aktuální kopie těchto skriptů (odtud se odesílá) |
| `artifacts/pilot/...` | vstupy se stejnou relativní cestou jako lokálně (kalibrace, fity, cache pixelů); v jobech read-only, výstupní oblast `artifacts/<area>` je připojená zapisovatelně |
| `datasets/libero_10` | TFDS prepared (M4-lite) |
| `runs/<pack>/` | správa balíku: `members/<n>/{args.txt,train.log,FAILED}`, `area`, kopie kódu, `code.sha256`, `inputs-<job>.sha256`, `job-ids.txt`, `segment-exit-codes.txt`; `runs/fits-<area>/` logy a exit kódy fitů |
| `logs/` | výstupy Slurmu |

Kontejner: `/work` = pracovní adresář (`artifacts` pod ním), `/code` kód (`PYTHONPATH=/code/src:/code/external/openvla`),
`/models/openvla-7b-finetuned-libero-10` checkpoint (revize `80970322…`, stejná jako lokálně), `/datasets`.

## Postup

**Zásada: GPU se sdílí.** A100 má 64 GB, doladění L128 zabere ~4.5 GB a jeden běh kartu nevytíží. Každá 1-GPU úloha
proto pouští paralelně více procesů. OMP vlákna se dělí rovným dílem z 8 CPU. Kolik procesů na kartu, se určí
kouřovým testem propustnosti (s/krok při K = 1, 2, 4).

```bash
# lokálně
LSSHOPT=<wrapper> deploy/leonardo/upload-code.sh          # vypíše <code_id>
# na Leonardu, z $Q
sbatch -A aifac_p02_1601 deploy/build.sbatch                # jednou: image (lrd_all_serial)
# fity: PER_TASK vrstev paralelně na jedné GPU, pole ceil(46/PER_TASK) úloh
sbatch -A aifac_p02_1601 --array=0-11 deploy/fit-l256.sbatch <code_id> pilot/2026-11-25-wc-l256 4
# doladění: balík členů na jedné GPU, řetěz 6h segmentů
bash deploy/submit-recover.sh new <label> <code_id> pilot/2026-11-25-leo-recovery members.txt
#   members.txt: "<name> <recover train args>" na řádek, např.
#   feat_quic_L128_1500 --checkpoint /models/openvla-7b-finetuned-libero-10 --dataset /datasets/libero_10/1.0.0/prepared
#       --pixel-cache artifacts/pilot/2026-11-19-tandem/pixels.pt --init-plan artifacts/pilot/2026-11-19-wc-high/m4_plan.json
#       --init-variant dinov2_mlp:quic:L128 --mode b --lrs 1e-4 --steps 1500 --eval-every 50 --layer-checkpoint
#       --checkpoint-segments 8 --attn-implementation sdpa --name <name>        (vše na jednom řádku)
bash deploy/submit-recover.sh continue runs/<pack>          # po pádu: členové navážou ze svého stavu
touch runs/<pack>/STOP                                      # zastavit řetěz po aktuálním segmentu
sbatch -A aifac_p02_1601 deploy/m4.sbatch <code_id> <area> <plan> <out> [--only <variant>... --max-frames N]
bash deploy/status.sh
```

Soubory členů balíků jsou verzované v `members/` (na Leonardu `$Q/deploy/members/`).

**Řetěz balíku** (`recover-pack.sbatch`, 6 h, `--signal=B:USR1@600`):
- Segment nejdřív odešle nástupce (`afterany`) a spustí všechny nedokončené členy paralelně.
- USR1 předá každému členovi. Ten uloží stav a skončí kódem 75.
- Člen s exit 0 má `run.json` a je hotový. Člen s jiným kódem dostane `members/<n>/FAILED` a vyřadí se, ostatní
  pokračují. Segment pak skončí kódem 1 a vypíše `QUIC-WC PACK SEGMENT FAILED MEMBER(S)`.
- Když už žádný člen nepokračuje, nástupce se zruší (`QUIC-WC PACK PASS`). Stav se navíc ukládá každých 250 kroků.
- `wc_exec` končí příkazem `exec singularity` a volá se vždy na pozadí, takže `$!` je proces kontejneru a USR1
  dojde až k traineru.

**Lokální test logiky** (napodobené `sbatch`, `scancel`, `singularity`; 2026-11-23): přerušení balíku USR1,
uložení a navázání členů, vyřazení selhaného člena, zrušení nástupce a balík fitů s přeskočením hotových vrstev.
Podrobnosti v `audit/2026-11-23-l128-l256-plan.md`.

Ověření dat: `data.sha256` a `dataset.sha256` (lokálně spočtené) zkontroluje na Leonardu `sha256sum --check` z `$Q`.
