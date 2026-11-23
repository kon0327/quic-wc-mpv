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
| `runs/<run>/` | správa runu: `args.txt`, `area`, kopie kódu, `code.sha256`, `inputs-<job>.sha256`, `job-ids.txt`, `segment-exit-codes.txt`, `train.log` |
| `logs/` | výstupy Slurmu |

Kontejner: `/work` = pracovní adresář (`artifacts` pod ním), `/code` kód (`PYTHONPATH=/code/src:/code/external/openvla`),
`/models/openvla-7b-finetuned-libero-10` checkpoint (revize `80970322…`, stejná jako lokálně), `/datasets`.

## Postup

```bash
# lokálně
LSSHOPT=<wrapper> deploy/leonardo/upload-code.sh          # vypíše <code_id>
# na Leonardu, z $Q
sbatch -A aifac_p02_1601 deploy/build.sbatch                # jednou: image (lrd_all_serial)
sbatch -A aifac_p02_1601 --array=0-45 deploy/fit-l256.sbatch <code_id> pilot/2026-11-25-wc-l256
bash deploy/submit-recover.sh new <label> <code_id> pilot/2026-11-25-leo-recovery -- \
    --checkpoint /models/openvla-7b-finetuned-libero-10 --dataset /datasets/libero_10/1.0.0/prepared \
    --pixel-cache artifacts/pilot/2026-11-19-tandem/pixels.pt --init-plan <plan> --init-variant <variant> \
    --mode b --lrs <lr> --steps <n> --eval-every 50 --layer-checkpoint --checkpoint-segments 8 \
    --attn-implementation sdpa --name <name>
bash deploy/submit-recover.sh continue runs/<run>           # po pádu
touch runs/<run>/STOP                                       # zastavit řetěz po aktuálním segmentu
sbatch -A aifac_p02_1601 deploy/m4.sbatch <code_id> <area> <plan> <out>
bash deploy/status.sh
```

Řetěz segmentů (`recover-segment.sbatch`, 6 h, `--signal=B:USR1@600`): na začátku segment odešle svého nástupce
(`afterany`). USR1 se předá traineru, ten uloží stav a skončí kódem 75, nástupce pak naváže. Exit 0 nástupce
zruší, jiný exit ho zruší a hlásí `QUIC-WC RECOVER FAILED`. Stav se navíc ukládá každých 250 kroků.

Ověření dat: `data.sha256` a `dataset.sha256` (lokálně spočtené) zkontroluje na Leonardu `sha256sum --check` z `$Q`.
