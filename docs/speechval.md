# speechval-dev

The dev half of the speechval validation/test partition: full `validation`/`dev` splits, except where noted (VoxPopuli and CoVoST2 are capped, see below),
listed in `configs/eval/suites/speechval-dev.yaml`.

| benchmark | spec | source | dataset_ids | env var |
|---|---|---|---|---|
| LibriSpeech | `configs/shar/librispeech-validation.yaml` | frozen | `librispeech-validation-{clean,other}` | `LIBRISPEECH_VALIDATION_SET` |
| VoxPopuli | `configs/shar/voxpopuli-dev.yaml` | frozen | `voxpopuli-<lang>-dev` (14) | `VOXPOPULI_DEV_SET` |
| FLEURS X->en | `configs/shar/fleurs24-st-xen-dev-full.yaml` | frozen | `fleurs-<lang>_en-dev` (23) | `FLEURS24_ST_XEN_DEV_SET` |
| FLEURS en->X | `configs/shar/fleurs24-st-enx-dev.yaml` | frozen | `fleurs-en_<lang>-dev` (23) | `FLEURS24_ST_ENX_DEV_SET` |
| CoVoST2 | `configs/shar/st-eval-campaign-v1-dev.yaml` | frozen | `covost2-<src>_en-dev` (21), `covost2-en_<tgt>-dev` (15) | `COVOST2_DEV_SET` |
| EuroparlST | `configs/shar/europarl-st-dev.yaml` | frozen | `europarl-st-<src>_<tgt>-dev` (72) | `EUROPARL_ST_DEV_SET` |
| PolySpeech-100 (SQA/SLU) | `configs/hf/polyspeech-100-pa_qt-200.yaml` | frozen, Jupiter-only | `polyspeech-pa_qt-<lang>` (24) | `POLYSPEECH_PA_QT_SET` |

LibriSpeech is frozen rather than read live from the Hub: `datasets` prepares
every split of `openslr/librispeech_asr`'s `clean`/`other` config even when only
`validation` is requested (~60 GB of training audio), which offline compute
nodes cannot do. The audio and transcripts are the same; the frozen set is built
from the Lhotse `librispeech/{clean,other}/validation` tree.

Not part of it: `fleurs24-asr-dev.yaml` (FLEURS ASR), and `fleurs24-st-xen-dev.yaml` (training's 100-per-language
subsample; the full twin above is separate).

Only dev is capped, per language or direction (VoxPopuli 1000, CoVoST2 2000).
VoxPopuli dev has 14 languages, not 16: et (47 usable cuts) and lt (3) are too small to score.
CoVoST2 has 36 directions: 21 X->en (ar ca cy de es et fa fr id it ja lv mn nl pt ru sl sv ta tr zh) and 15 en->X
(ar ca cy de et fa id ja lv mn sl sv ta tr zh). The `speechval-{dev,test}` suites slice only the campaign's
language scope -- official EU-24 plus ru/uk -- so their CoVoST2 rows are 11 X->en (de es et fr it lv nl pt ru sl sv)
and 5 en->X (de et lv sl sv); the other 20 directions stay in the frozen sets but are not run. Filtering lives in
the suite, not the spec: the spec hash must keep matching the frozen set.

## FLEURS en->X references

`configs/refs/fleurs-<lang>-reference-dev.json` (23 targets) come from FLEURS `dev.tsv` at the pinned revision of
`google/fleurs`. Needs internet (mollete/nyx), already committed:

```bash
python scripts/build_fleurs_reference.py bg_bg cs_cz da_dk de_de el_gr es_419 et_ee fi_fi fr_fr ga_ie hr_hr hu_hu \
    it_it lt_lt lv_lv mt_mt nl_nl pl_pl pt_br ro_ro sk_sk sl_si sv_se --splits validation
```

A target lacks some English sentences (nl has 117 of 150 ids), so en->X sets are smaller than the audio;
the difference is `dropped_no_reference` in `frozen_set.json`.

## LibriSpeech validation (frozen)

`configs/shar/librispeech-validation.yaml` freezes `librispeech/{clean,other}/validation`
from the Lhotse tree (5567 samples: clean 2703, other 2864). Do not use the HF
`spec` for it: `datasets` prepares every split of `openslr/librispeech_asr`'s
`clean`/`other` config even when asked for `validation`, ~60 GB of training
audio, which offline compute nodes cannot fetch.

```bash
LOCAL_DATASETS_DIR=/path/to/shar \
  PYTHONPATH=. melteval freeze configs/shar/librispeech-validation.yaml -o <frozen>/librispeech-validation
```

`PYTHONPATH=.` is not optional: the artemis venv's editable install of `melteval` points at another
checkout, so a bare `melteval freeze` can run an older reader and silently write records this one would
not (`sources[*].source_text_missing` in `frozen_set.json` is how you notice).

## Freezing (CPU only)

What was run (2026-11-06). `$LOCAL_DATASETS_DIR` is not set in a jupiter login shell; the Shar trees are:

* **jupiter**: raw `AZEROS_DIR=/e/data1/smurf4eu-data/speech/azeros` has `voxpopuli/<lang>/validation` for all 16
  languages and `fleurs/<locale>/validation` for 18 locales (no el_gr, pl_pl, ro_ro, sk_sk, sl_si, sv_se), but both
  are plain Shar without `.idx`. The 6 missing FLEURS validation splits were copied from the nyx tree (indexed already)
  into `/e/data1/smurf4eu-data/speech/shar/fleurs/<locale>/validation` and symlinked into the indexed dev tree below. The existing indexed tree (`.../calvo-bartolome1/azeros-indexed`) holds only `test`,
  so the validation splits were indexed into `/e/data1/smurf4eu-data/speech/azeros-indexed` (symlinks + `.idx`, small).
  There was no CoVoST2 on jupiter: `covost2/<dir>/{dev,test}` for all 36 directions (~56 GB, indexed already) and the
  `test` splits of the 6 FLEURS locales above were copied from the nyx tree (`rsync -rt`) into
  `/e/data1/smurf4eu-data/speech/shar/{covost2,fleurs}/`.
* The indexed tree used by the freeze is `/e/data1/smurf4eu-data/speech/azeros-indexed` (on data1, not scratch):
  `fleurs/<24 locales>/{validation,test}` and `voxpopuli/<14>/validation`; the 6 copied locales are symlinks to the shar tree.
* **nyx/artemis**: `/mnt/scratch-nyx/giuseppe/melt/melt-data/shar` is already indexed and has `covost2/*_en/dev`.

```bash
# jupiter (venv with lhotse: $PROJECT/calvo-bartolome1/venvs/freeze-eval; code from this repo via PYTHONPATH)
export AZEROS_DIR=/e/data1/smurf4eu-data/speech/azeros AZEROS_INDEXED_DIR=/e/data1/smurf4eu-data/speech/azeros-indexed
python scripts/index_shar.py $AZEROS_DIR $AZEROS_INDEXED_DIR \
    fleurs/{en_us,es_419,fr_fr,de_de,it_it,nl_nl,pt_br,hu_hu,fi_fi,cs_cz,hr_hr,bg_bg,lv_lv,da_dk,lt_lt,et_ee,ga_ie,mt_mt}/validation  # + el_gr pl_pl ro_ro sk_sk sl_si sv_se: copied from nyx, see above \
    voxpopuli/{en,de,fr,es,pl,it,ro,hu,cs,nl,fi,hr,sk,sl}/validation
export LOCAL_DATASETS_DIR=$AZEROS_INDEXED_DIR F=/e/data1/smurf4eu-data/speech/frozen-dev
for s in fleurs24-st-xen-dev-full fleurs24-st-enx-dev voxpopuli-dev; do PYTHONPATH=. melteval freeze configs/shar/$s.yaml -o $F/$s; done

# jupiter, CoVoST2 (copied tree, see above)
LOCAL_DATASETS_DIR=/e/data1/smurf4eu-data/speech/shar PYTHONPATH=. melteval freeze configs/shar/st-eval-campaign-v1-dev.yaml -o $F/st-eval-campaign-v1-dev

# nyx / artemis (same set, for runs there)
LOCAL_DATASETS_DIR=/mnt/scratch-nyx/giuseppe/melt/melt-data/shar \
  PYTHONPATH=. melteval freeze configs/shar/st-eval-campaign-v1-dev.yaml -o /mnt/scratch-artemis/giuseppe/frozen/speechval-dev/st-eval-campaign-v1-dev
```

All jupiter frozen sets live in `/e/data1/smurf4eu-data/speech/frozen-dev` (re-frozen on 2026-11-10 from the data1 indexed
tree, with all 36 CoVoST2 directions; the previous sets, which pointed at a scratch tree, are in `frozen-dev-superseded`).
Counts: VoxPopuli 13034, FLEURS X->en 8261, FLEURS en->X 8819, CoVoST2 61452 (36 directions). LibriSpeech validation (5567) is frozen per site from that site's Lhotse tree.

The test counterparts of the two sets that changed are in `/e/data1/smurf4eu-data/speech/frozen-test`:
`covost2-test` (36 directions, 329103 samples; env `COVOST2_SET`) and `fleurs24-st-xen-test` (23 directions, 18816;
env `FLEURS24_ST_XEN_SET`). VoxPopuli and FLEURS en->X test were already complete.

Frozen sets (locators are absolute paths, so they only work on their own machine):

| env var | path |
|---|---|
| `LIBRISPEECH_VALIDATION_SET` | artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/librispeech-validation`; jupiter `${PROJECT}/${USER}/frozen-dev/librispeech-validation` (the two validation shards copied from artemis, see below) |
| `VOXPOPULI_DEV_SET` | jupiter `/e/data1/smurf4eu-data/speech/frozen-dev/voxpopuli-dev`; artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/voxpopuli-dev` |
| `FLEURS24_ST_XEN_DEV_SET` | jupiter `/e/data1/smurf4eu-data/speech/frozen-dev/fleurs24-st-xen-dev-full` (23 directions); artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/fleurs24-st-xen-dev-full` |
| `FLEURS24_ST_ENX_DEV_SET` | jupiter `/e/data1/smurf4eu-data/speech/frozen-dev/fleurs24-st-enx-dev`; artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/fleurs24-st-enx-dev` |
| `COVOST2_DEV_SET` | jupiter `/e/data1/smurf4eu-data/speech/frozen-dev/st-eval-campaign-v1-dev`; artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev/st-eval-campaign-v1-dev` (36 directions, 61452) |
| `EUROPARL_ST_DEV_SET` | artemis `/mnt/scratch-artemis/giuseppe/frozen/speechval/europarl-st-dev` (72 directions, 36000); jupiter `${PROJECT}/${USER}/frozen/europarl-st-dev` |
| `POLYSPEECH_PA_QT_SET` | jupiter `/e/project1/e-ext-2025e01-100/attanasio1/frozen-dev/polyspeech-100-pa_qt-200` (24 languages, 4800; `POLYSPEECH_ROOT` is the reconstruction) |

`infra/sites/jupiter.sh` exports the six dev variables when the set is present,
looking in `$SPEECHVAL_DEV_FROZEN_ROOT`, then the shared data1 tree, then
`${PROJECT}/${USER}/frozen-dev`; on a site without them the suite's slice fails
at plan time rather than reading someone else's audio.

### speechval-test frozen sets (artemis, 2026-12-09)

The test suite (`configs/eval/suites/speechval-test.yaml`) needs sets of its own.
They live in `/mnt/scratch-artemis/giuseppe/frozen/speechval-test/`, except
Europarl, which stays next to its dev twin. `infra/sites/artemis.sh` exports them
guarded, exactly like the dev block.

| env var | set | sources | samples | hours |
|---|---|---|---|---|
| `VOXPOPULI_SET` | `voxpopuli-test` | 16 | 16,529 | 46.9 |
| `MLS_TEST_SET` | `mls-test` | 8 | 17,702 | 73.8 |
| `FLEURS24_ASR_SET` | `fleurs24-asr-test` | 26 | 20,988 | 68.2 |
| `FALAR_TEST_SET` | `falar-test` | 1 (pt) | 16,376 | 100.6 |
| `ITALIC_TEST_SET` | `italic-test` (OOD suite) | 3 (it) | 5,668 | - |
| `OUVIA_TEST_SET` | `ouvia-test` (OOD suite) | 1 (en) | 1,738 | - |
| `FLEURS24_ST_XEN_SET` | `fleurs24-st-xen-test` | 25 (incl. ru/uk) | 20,341 | 66.4 |
| `FLEURS24_ST_ENX_SET` | `fleurs24-st-enx-test` | 25 (incl. ru/uk) | 15,703 | 43.0 |
| `COVOST2_SET` | `covost2-test` | 36 | 329,103 | 520.7 |
| `EUROPARL_ST_TEST_SET` | `europarl-st-test` | 72 | 88,227 | 230.8 |

LibriSpeech test is a frozen set too (`librispeech-test`, from the local Lhotse
tree; 5,559 cuts); MCIF and AIR-Bench are HF specs. These frozen sets total
~524k speech samples / ~1,150 h of audio (CoVoST2's 36 directions alone are
half of it), though the suite only *runs* the EU-24 + ru/uk slices of CoVoST2 —
16 of its 36 directions. Roughly 4x the dev suite.

How they were built:

* `fleurs24-asr-test` and `fleurs24-st-xen-test` were **copied** from
  `/mnt/scratch-nyx/giuseppe/melteval-verify/` after checking their embedded
  `spec` equals the current YAML (the X->en one already has the 25 sources,
  including the ru/uk probes).
* VoxPopuli, MLS, FLEURS en->X (25 targets: 23 EU + ru/uk probes), CoVoST2 and FALAR were frozen on artemis from
  the nyx Shar tree. Note VoxPopuli's spec reads `${AZEROS_INDEXED_DIR}`, so on
  nyx/artemis freeze it with `AZEROS_INDEXED_DIR=/mnt/scratch-nyx/giuseppe/melt/melt-data/shar`
  (not `LOCAL_DATASETS_DIR`); the freezer drops empty-text cuts (16,991 -> 16,529).
* FALAR is `configs/shar/falar-test.yaml`: Portuguese parliamentary speech,
  16,376 cuts / 100.6 h, punctuated `supervisions[0].text`, `basic` normalizer.

```bash
export LOCAL_DATASETS_DIR=/mnt/scratch-nyx/giuseppe/melt/melt-data/shar
F=/mnt/scratch-artemis/giuseppe/frozen/speechval-test
PYTHONPATH=. melteval freeze configs/shar/mls-test.yaml             -o $F/mls-test
PYTHONPATH=. melteval freeze configs/shar/fleurs24-st-enx-test.yaml -o $F/fleurs24-st-enx-test
PYTHONPATH=. melteval freeze configs/shar/falar-test.yaml           -o $F/falar-test
PYTHONPATH=. melteval freeze configs/shar/st-eval-campaign-v1.yaml  -o $F/covost2-test
AZEROS_INDEXED_DIR=$LOCAL_DATASETS_DIR \
  PYTHONPATH=. melteval freeze configs/shar/voxpopuli-test.yaml     -o $F/voxpopuli-test
```

**LibriSpeech on jupiter.** The HF `spec` is not usable there (see above) and
the site has no LibriSpeech Shar tree. Copy just the validation shards, with
their `.idx` files, into the per-user Shar root and freeze with the same spec
and seed, which reproduces the artemis set exactly (5567 samples):

```bash
cd /mnt/scratch-nyx/giuseppe/melt/melt-data/shar
rsync -aR librispeech/clean/validation librispeech/other/validation \
  jupiter:${PROJECT}/${USER}/melt-data/shar/

# on jupiter, in a venv with melt + lhotse (freeze-eval) and this repo on PYTHONPATH
LOCAL_DATASETS_DIR=${PROJECT}/${USER}/melt-data/shar \
  melteval freeze configs/shar/librispeech-validation.yaml -o ${PROJECT}/${USER}/frozen-dev/librispeech-validation
```

Samples (capped sets, see below): VoxPopuli 13034 (1000 each for en, de, fr, es, pl, it, ro, hu, cs, nl; sl 889,
hr 789, fi 687, sk 669). The freezer drops cuts with empty `text` (VoxPopuli validation has untranscribed cuts: hr
loses 496 of 1285). FLEURS X->en 8261 (23 directions, source text present in every record); FLEURS en->X 8819 (23 directions;
see `dropped_no_reference` per source, expected; source text present too); CoVoST2 61452 (36 directions, capped at 2000 each;
the jupiter and artemis sets are identical in size).

## MetricX sources

MetricX-24 is reference-based: its input is `source: <src> candidate: <hyp> reference: <ref>`. The three
ST families are meant to be scored that way, so a FLEURS score is comparable with CoVoST2 and Europarl.

The artemis FLEURS sets were re-frozen on 2026-11-23 to carry their source transcripts: the specs had
`source_text_field: supervisions.0.text` since 2026-11-10, but the freeze had run through a venv whose
editable `melteval` pointed at an older checkout without list-index support in `_nested_value`, so every
record was written with `source_text: null` under the correct `spec_hash`. The rebuilt sets keep the same
`spec_hash`, `sample_key`, audio, target and `cut_id` — only `source_text` differs — and the previous
manifest is kept next to them as `manifest.jsonl.prev`. Jupiter's sets already carried the source and,
checked record by record against the rebuilt artemis ones, are identical.

`metricx_scorer` computes one score per sample (`scores.metricx_scorer.value`, in [0, 25]; `-1.0` for a
sample with no completion, out of range on purpose — inspect reads a root-level `nan` as "unscored" and
would drop the sample from every metric). `metricx` is the mean of those values, `metricx_coverage` the
fraction with an output, and `metricx_source_coverage` the fraction whose input had a non-empty source.
The per-sample values are what bootstrap CIs are computed over.

Logs scored before the rebuild are filled in by `scripts/rescore_fleurs_metricx.py`, which reads the
frozen set named by `MELTEVAL_SOURCE_MANIFEST` (the same variable `metricx_scorer` falls back to, because
`inspect score` drops `-S` when it rebuilds a log's scorers), refuses any slice below 100% source
coverage, and rewrites each log in one `inspect score --action overwrite` pass with **no** `--scorer`, so
both recorded scorers are recomputed together.

Do not use `scripts/evaluate.py score --rescore` on an ST benchmark: it passes one scorer to
`--action overwrite`, which deletes the slice's other post-hoc scorer (`corpus_bleu` disappears).

The backfill was run on artemis on 2026-11-23 for all 381 FLEURS logs in the worklog (7 fondue
checkpoints, Canary, Qwen3-Omni): 141,387 samples, source coverage 1.0 everywhere, 18 SLURM jobs,
~11 GPU-hours. Every slice's BLEU/chrF/spBLEU is bit-identical to what it was; only MetricX moved.
The Qwen3-Omni row barely changes (|Δ| < 0.006) because its logs already had the sources — the
scorer's batch-of-1 inference differs from batch-of-N in bf16, no more.

The one large move is worth knowing about: fondue's `en->mt` slices go from ~5.0 to ~20.0 at six of
the seven checkpoints (`step-3000` from 10.0 to 11.9). That is not a scoring artefact. Fondue emits
English for Maltese — the slice's BLEU against the Maltese reference is 0.14 (Canary, which does
translate: 30.4 BLEU, MetricX 4.54) — and the reference-only MetricX was reporting a low error for an
untranslated candidate. Any FLEURS MetricX number from before this backfill was measured without a
source; do not mix the two.

## Caps

Running the full dev splits (CoVoST2 53.7k samples, VoxPopuli 18k) takes too long, so those two are capped with
`max_samples` in the spec; the freezer's seeded shuffle picks the samples, so a cap is reproducible. FLEURS and
LibriSpeech are run in full.

* VoxPopuli: 1000 per language. Full frozen counts per language (after untranscribed cuts are dropped): de 2109,
  en 1753, fr 1727, pl 1662, es 1631, ro 1371, it 1257, nl 1229, cs 1095, hu 1054, sl 889, hr 789, fi 687, sk 669.
  Languages under 1000 keep everything. et (47) and lt (3) are not in the dev set: too small to score.
* CoVoST2: 2000 per direction (10,000 in total, from 53,692).

The uncapped sets are kept next to the capped ones, renamed `*.full` (CoVoST2 on both machines, VoxPopuli on jupiter;
the uncapped VoxPopuli set still includes et and lt).

## PolySpeech (SQA/SLU, Jupiter only)

The dev partition's SQA/SLU row. It lives in its own suite,
`configs/eval/suites/speechval-polyspeech.yaml`, rather than in
`speechval-dev.yaml`: the reconstruction
(`/e/data1/smurf4eu-data/speech/polyspeech-100`, revision `5c92353`) is on
Jupiter only, so folding it into the shared suite would make every artemis
dev-suite run fail on an unset `${POLYSPEECH_PA_QT_SET}`. The dev partition is
the union of the two suites.

`pa_qt` (passage audio, question and options as text), 24 languages (EU-24 plus
uk and ru), **200 samples per language, seed 0: 4,800 records, 109.1 h**. The
spec is `configs/hf/polyspeech-100-pa_qt-200.yaml`: the full `pa_qt` spec with
`max_samples: 200` on every source. This is a screening subset — do not compare
it with full-set PolySpeech numbers, whose 24 × 801 samples cost ~5× the GPU
time. Freeze it where the audio is:

```bash
export POLYSPEECH_ROOT=/e/data1/smurf4eu-data/speech/polyspeech-100
PYTHONPATH=. melteval freeze configs/hf/polyspeech-100-pa_qt-200.yaml -o <frozen>/polyspeech-100-pa_qt-200
python scripts/frozen_length_stats.py <frozen>/polyspeech-100-pa_qt-200 --json <frozen>/polyspeech-100-pa_qt-200/length_stats.json
```

**Passages are long-form.** The SMURF run trains with `max_duration: 40 s`, and
the selected subset is well outside it: **n = 4,800, mean 81.8 s, median 79.2 s,
p90 127.8 s, p95 145.0 s, max 255.5 s, and 88.8% exceed 40 s**. Only mt (23.0%)
and uk (37.5%) are substantially inside the window; the other 22 languages are
81–99% over it. The per-language table is next to the frozen set
(`length_stats.json`). The row is SMURF-only for now; the 30–40 s baselines
cannot run it.

**Pilot (2026-11-19).** Two checkpoints (102k and 594k), 24 slices each, 4 GPUs:
both finished in ~15.5 min with 0 failed slices, after a 4 h 33 m queue wait.
Macro choice accuracy was **0.464 (102k)** and **0.454 (594k)** against 0.25
chance, with mean `unresolved_rate` 0.001 and 0.000; per-language accuracy ranged
0.41–0.53 and 0.41–0.52. The near-flat 102k→594k trend is the useful signal:
the model is far above chance but not improving on this extrapolated setting.
`mcq_scorer` needed one fix first: it only read a letter at the start or end of
a completion, not an explicit mid-sentence "the correct answer is C", which
counted 55% of a smoke's answers as unresolved.

**Full battery (2026-11-19).** All 84 checkpoints, 24 slices each (2,016 runs),
0 failed. Macro choice accuracy **0.443–0.474, median 0.457**; mean
`unresolved_rate` 0.0005. The trend is flat from 102k to 600k (0.464 at 102k,
0.455 at 600k). Per-language values ranged 0.41–0.52; the seven-language
question set (de et hu lt nl ro ru) is not a parallel split, so do not read that
range as a language ranking. At ~15.5 min per 24-slice pack on 4 GPUs the whole
battery cost roughly 90 GPU-hours.

Seven languages (de et hu lt nl ro ru) use a different 801-question set from
the other 17. Per-language numbers are still comparable on their own; a
cross-language mean is not a parallel split, so compare those seven on the
question overlap (`extra.index` / `extra.qid`).

## Canary-1B-v2 baseline (artemis, 2026-11-12)

First row of the suite: `configs/eval/speechval-canary.yaml`, output
`${EVAL_ROOT}/speechval-canary`. 92 supported slices (78 skipped: FLEURS `ga`,
10 non-EU CoVoST directions each way, 56 non-English Europarl pairs). MetricX
ran post-hoc for FLEURS and Europarl; CoVoST has the inline BLEU/chrF only, as
the suite declares.

Frozen sets used (artemis, under `/mnt/scratch-artemis/giuseppe/frozen/speechval-dev`):

| set | spec_hash | samples | hours |
|---|---|---|---|
| librispeech-validation | `6cfe26369984` | 5567 | 10.5 |
| voxpopuli-dev | `6c8ac5cc07c7` | 13034 | 38.0 |
| fleurs24-st-xen-dev-full | `968f8151b34e` | 8261 | 25.9 |
| fleurs24-st-enx-dev | `e77d0be19482` | 8819 | 23.3 |
| st-eval-campaign-v1-dev | `cb0993207c8e` | 61452 | 94.3 |

Headline numbers (macro over the slices the model supports; WER is a mean of
per-slice corpus WER, not a pooled corpus figure):

| benchmark | metric | Canary-1B-v2 |
|---|---|---|
| LibriSpeech validation-clean | WER | 2.3 % |
| LibriSpeech validation-other | WER | 4.3 % |
| VoxPopuli dev (14 languages) | WER | 9.5 % |
| FLEURS X->en (22) | BLEU / MetricX | 28.0 / 5.14 |
| FLEURS en->X (22) | BLEU / MetricX | 28.9 / 4.58 |
| CoVoST2 X->en (11) | BLEU | 38.0 |
| CoVoST2 en->X (5) | BLEU | 30.1 |
| EuroparlST en<->X (16) | BLEU / MetricX | 32.2 / 4.12 |

## SMURF, Fondue and Cohere baselines (artemis, 2026-11-12/13)

Three more families on the same suite and frozen sets. Macro means over the slices
the model ran; WER is a mean of per-slice corpus WER; `BLEU/MetricX` are the
inline BLEU and the post-hoc MetricX-24 hybrid XXL score (lower is better).

| model | LibriSpeech | VoxPopuli | FLEURS X->en | FLEURS en->X | CoVoST X->en | CoVoST en->X | Europarl X->en | Europarl en->X |
|---|---|---|---|---|---|---|---|---|
| canary-1b-v2 | 3.3 % | 9.5 % | 28.0 / 5.14 | 28.9 / 4.58 | 38.0 / 5.43 | 30.1 / 5.62 | 34.6 / 4.58 | 29.9 / 3.67 |
| eurollm-speech-16n-step-600000 | 3.6 % | 11.8 % | 11.2 / 3.59 | 29.3 / 4.01 | 20.8 / 10.23 | 28.5 / 5.87 | 6.7 / 13.85 | 26.0 / 5.53 |
| fondue-step-3000 | 4.0 % | 11.0 % | 22.2 / 5.31 | 18.8 / 7.22 | 28.2 / 6.58 | 15.2 / 9.28 | 28.7 / 5.34 | 24.8 / 4.99 |
| fondue-step-17000 | 3.1 % | 9.3 % | 23.7 / 4.63 | 18.8 / 6.54 | 28.9 / 5.90 | 17.5 / 7.63 | 30.2 / 4.84 | 27.1 / 4.27 |
| fondue-step-20000 | 3.0 % | 9.4 % | 23.6 / 4.57 | 18.1 / 6.69 | 29.1 / 5.89 | 17.8 / 7.51 | 29.8 / 4.87 | 27.0 / 4.28 |
| cohere-transcribe-03-2026 | 1.9 % | 7.8 % | – | – | – | – | – | – |
| fondue-step-26000 | 2.9 % | 9.3 % | 23.1 / 4.70 | 18.2 / 6.83 | 28.8 / 5.86 | 18.1 / 7.36 | 29.9 / 4.94 | 27.0 / 4.33 |
| qwen3-omni-30b-a3b-instruct † | 1.9 % | 9.6 % | 34.4 / 2.37 | 27.1 / 4.85 | 42.1 / 3.29 | 27.2 / 5.65 | 38.9 / 3.68 | 33.0 / 2.94 |

† Qwen3-Omni's macro is over the slices it can hear, and fewer of them: 6 of
14 VoxPopuli languages, 6 of 23 FLEURS X->en sources, 10 of 21 CoVoST2 X->en
sources, 6 of 8 Europarl X->en. Its BLEU is therefore not a like-for-like
number against the rows above; see its section below for the coverage and the
per-benchmark split.

Checkpoints and how they are loaded:

- **SMURF**: `eurollm_speech_16_nodes_run_1_asr_long/checkpoints/step=600000.ckpt`
  (21.8 GB), pulled from jupiter to
  `/mnt/scratch-nyx/giuseppe/checkpoints/smurf/...`. Loaded with
  `configs/smurf/eurollm_override_config.yaml` (`prompt_format: eurollm`;
  the stored value is the training default `qwen`) and the `smurf-eval` venv.
  CoVoST2 runs in the 16 en<->EU directions the model covers (MetricX now included).
- **Fondue**: `checkpoint-3000`, `checkpoint-17000`, `checkpoint-20000` and `checkpoint-26000`
  (newest verified on 2026-11-13) from
  `/mnt/scratch-nyx/giuseppe/fondue-keep/` (HF-format MELT checkpoints,
  whisper-large-v3 + EuroLLM-1.7B). They were saved without a processor or
  `training_config.yaml`; both come from the run output
  (`/mnt/scratch-nyx/giuseppe/melt/outputs-fondue/Fondue/`). The MoE audio
  adapter needs the `main` training checkout, layered over the melteval venv by
  `pyextras/melt-main/activate`. Evaluation uses one fixed prompt per task
  (`configs/melt/fondue-eval-format.yaml`), not the run's random selection.
- **Cohere Transcribe**: `CohereLabs/cohere-transcribe-03-2026` (2B conformer
  encoder-decoder), pinned revision `d552dadc2922`,
  `melt/hf/cohere_transcribe` (see `docs/baseline-providers.md`). ASR only,
  so the five ST benchmarks are skipped, and of VoxPopuli's 14 slices only
  the seven languages it covers ran (`en de es fr it nl pl`): nine slices in
  all. The language is the instruction (`asr: "{lang_code}"`) because the
  processor takes one language per call and the model has no language
  detection. Its Hub repo is gated; the checkpoint was staged into the
  site's HF cache with `prefetch` from a login node.

Read the SMURF row with its coverage in mind: this is the `asr_long` run, and on
ST it translates `de/da/el` but echoes `cs/es/et/fi`, while Europarl `de->en`
comes back in German — a model behaviour the suite is meant to surface, not a
prompt mismatch (`FLEURS de->en` is a correct English translation).

## Qwen3-Omni baseline (jupiter, 2026-11-20/21)

`configs/eval/speechval-qwen3-omni.yaml`, output
`${EVAL_ROOT}/speechval-qwen3-omni`: `melt/hf/qwen3_omni`
(`Qwen/Qwen3-Omni-30B-A3B-Instruct`, revision `26291f79`, 66 GB bf16, from the
shared HF cache), the two dev suites together as one row of the baseline
matrix, 142 slices. The talker is dropped and the provider turns the
processor's 30 s truncation off, so PolySpeech's long passages go in whole.

**Coverage.** Qwen3-Omni takes speech in 19 languages (en zh ko ja de ru it fr
es pt ms nl id tr vi yue ar ur), so the model entry skips the 52 dev slices
whose *source audio* is another language, the Canary/Whisper convention: 8
VoxPopuli, 17 FLEURS X->en, 11 CoVoST2 X->en, and 16 Europarl pairs with Polish
or Romanian on the source side. Every en->X direction runs (the target side is
text, 119 languages), as does every Europarl pair between the other eight
languages. The macro is therefore over a smaller language set than the other
rows and is not like-for-like — see the footnote on the table above.

| benchmark | slices | metric | Qwen3-Omni |
|---|---|---|---|
| LibriSpeech validation clean / other | 2 | WER | 1.37 % / 2.47 % |
| VoxPopuli dev (en de fr es it nl) | 6 | WER | 9.62 % |
| FLEURS X->en (de es fr it nl pt) | 6 | BLEU / MetricX | 34.4 / 2.37 |
| FLEURS en->X (all 23) | 23 | BLEU / MetricX | 27.1 / 4.85 |
| CoVoST2 X->en (10 of 21) | 10 | BLEU / MetricX | 42.1 / 3.29 |
| CoVoST2 en->X (all 15) | 15 | BLEU / MetricX | 27.2 / 5.65 |
| Europarl X->en | 6 | BLEU / MetricX | 38.9 / 3.68 |
| Europarl en->X | 8 | BLEU / MetricX | 33.0 / 2.94 |
| Europarl, pairs without English | 42 | BLEU / MetricX | 25.3 / 4.12 |
| PolySpeech pa_qt (24 languages) | 24 | accuracy | 0.750, unresolved 0.000 |

PolySpeech is where this row earns its place: 0.750 macro accuracy against
0.46 for the SMURF battery, with per-language values from 0.42 (mt) to 0.94
(en). The benchmark's passages are far outside the 40 s window the SMURF run
trained on, and this model was not trained on it at all.

**Cost.** 142 slices, ~190 h of audio. The first six packs (24 slices each, 6 h
cap) timed out: one CoVoST2 or Europarl direction takes 40-70 min, and the two
CoVoST2 en->mn/en->ta directions take ~7 h because their target script tokenizes
byte-wise (~12 s a sample). The final shape is 8 slices per pack (two per GPU)
with an 8 h cap; the whole row is ~40 GPU-hours, after a 10 h queue wait for the
first attempt.

**Two harness gaps it found.**

- The fallback language table stopped at EU-24 + ru/uk, so `{src_lang}` for
  CoVoST2's ar/ja/tr/... made 14 slices fail with "Unsupported language ISO
  code" instead of running. `SMURF_LANGUAGE_NAMES` now carries the CoVoST2
  languages outside Europe; the training package's own names still win where it
  has them.
- Japanese BLEU needs `sacrebleu[ja]` (`mecab-python3` + `ipadic`), which the
  shared `smurf-eval` venv does not have and is not writable. Install it into a
  private target dir and put that on `PYTHONPATH` for the run:

  ```bash
  uv pip install --target $PROJECT/$USER/pyextras/ja --python $VENV python "sacrebleu[ja]"
  export PYTHONPATH=$PWD:$PYTHONPATH:$PROJECT/$USER/pyextras/ja
  ```

MetricX-24 hybrid XXL ran post-hoc over all five ST benchmarks
(`evaluate.py score`, coverage 1.000, 8-34 min a benchmark); the headline
BLEU/WER/accuracy are computed inline.
