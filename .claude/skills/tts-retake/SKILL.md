---
name: tts-retake
description: Set up and run tts-retake (quality-gated MOSS-TTSD dialogue synthesis) on the user's machine or cluster. Use when the user wants to synthesize two-speaker dialogues with MOSS-TTSD, write a tts-retake cluster file for their environment, or start, monitor or resume a tts-retake job.
---

# tts-retake

Goal: a working cluster file for this environment, a validated job, and a running controller. Ask the user only for what you cannot find.

## 1. Find out where you are

- `nvidia-smi --query-gpu=index,name,memory.total --format=csv` shows local GPUs.
- `command -v sbatch` tells whether this is a SLURM cluster. If it is:
  - `sacctmgr -nP show assoc user=$USER format=account,partition,qos` lists the accounts.
  - `sinfo -o "%P %G %l %c %m"` lists partitions, GPU types, time limits, CPUs and memory.
  - Note GPU types with less than 20 GB (for example 2080, 1080, P100): put their nodes in `exclude`, or leave them in and they will only run checks.
- Find Python environments: an environment that imports `torch`, `torchaudio`, `transformers` and `soundfile` for synthesis, and one that imports
  `torch`, `whisper`, `speechbrain`, `librosa` and `soundfile` for checks. They may be the same. The controller needs Python 3.11 or newer.
- Find the MOSS-TTS repository (the folder with `clis/moss_ttsd_app.py`) and the Hugging Face cache that holds `OpenMOSS-Team/MOSS-TTSD-v1.0`.
  If compute nodes have no internet, set `HF_HUB_OFFLINE = "1"` in the synthesis environment.

## 2. Write the cluster file

Start from `configs/clusters/local.toml` (one machine) or `configs/clusters/slurm.toml` (SLURM) and save it as
`configs/clusters/<site>.local.toml`, which git ignores. Fill in:

- `[synth] moss_cli_dir`, `[engines.synth] python` and `env`, `[engines.check] python` and `env`, `[worker] python`.
- SLURM: `account`, `partition`, `gres`, `time`, `mem` for `[slurm.gpu]` and `[slurm.cpu]`; `max_jobs`, `max_pending`, `max_cpus`,
  `max_mem_gb` within the user's allocation; `setup` lines the site needs (modules, `umask`).
- Local: `gpus` ("auto" or a list of indices) and `cpu_workers`.

Every other setting has a default in `src/tts_retake/config.py`; an unknown key is an error, so typos show up at once.

## 3. Validate

```bash
tts-retake check-config job.toml --cluster configs/clusters/<site>.local.toml
```

Fix every line that is not `ok`. On SLURM it prints both job scripts and runs `sbatch --test-only`; start estimates from `--test-only` are
often pessimistic, so a late estimate is not a reason to change partitions.

## 4. Run

1. Smoke test with one dialogue: `tts-retake run job.toml --cluster <file> --limit 1`. Expect `output/<id>/dialogue.wav` and a `done` line.
2. Full run. The controller must stay up for the whole job: use `tmux`/`nohup` on a machine that allows long processes, or submit the
   controller itself as a 1-CPU SLURM job on clusters that kill long processes on login nodes.
3. Progress: `tts-retake status job.toml`. Worker logs are in `output/.run/logs/`, task errors in `output/.run/errors.log`.
4. After a stop or crash, run the same command again; it continues from the files on disk.

## 5. Read the results and fix what is left

`output/<id>/verdict.json` names each chunk's problems and, in `turns_by_reason`, the turns behind them; `chunk_NNN.words.json` is
what Whisper heard. Lessons from a seven-language run of 3,500 dialogues:

- Read the transcript before redoing audio. Many word errors are spelling: numbers, drug names, kanji vs kana, Chinese homophones,
  Korean spacing, spelled-out letters. Fix such cases in the scorer (`scoring.py`), and only with a rule that makes no chunk of the
  whole run score worse: simulate it on every chunk first (adding "huh" as a filler failed that test).
- Prefer the smallest fix: one turn before a chunk, a chunk before a dialogue. Every take is kept only if strictly better, so a fix
  never trades one problem for another.
- Speaking rate is in English-equivalent words per minute (`language.py` factors, measured on parallel text). Slow chunks of
  dictation, spelled names or lists are content, not defects.
- `possible drift` on a turn under 3 s is often an ECAPA borderline value; listen before redrawing. Whisper also mishears short
  replies in context (English "Ha" as "Huh", a lone Spanish "Sí" dropped), so a good fix can still score one word worse and is kept
  out by the strict rule: listen to those.
- Silent turns ('...' alone) make MOSS-TTSD keep the silent speaker's voice for the next turn: 0.4% of turns, yet 24% of
  single-turn voice swaps. tts-retake never opens a chunk with one and redoes such turns with the context starting at the target.
  When writing scripts, prefer a `pause` on the previous turn over a silent turn.
- Letter-by-letter spellings must be written 'C. A. R.' to be spelled (tts-retake rewrites 'C-A-R' for synthesis). Japanese
  medical kanji are often misread (子宮 as こみや); turn redos synthesize Japanese in kana (install fugashi and unidic-lite).
- Whisper on a whole chunk sometimes skips a sentence that is there: before redoing a "missing" turn by hand, transcribe the
  turn's segment alone. Fillers (ähm, ええ, Mhm) have weak speaker embeddings and draw false drift flags.
- A turn whose voice stays wrong across many draws points at the reference clip: give that speaker another voice of the same gender
  and age in the input, rerun the dialogue, and keep whichever version checks better.
- If you edit chunk audio outside tts-retake (leveling, de-clicking, splicing), the chunk is checked again on the next run; never copy
  old check files over. Cut at quiet points of the signal, not at Whisper word times (off by 0.2-0.5 s), and never leave digital
  silence inside a chunk: Whisper invents words on it.

## Notes

- Seven languages (en, zh, fr, es, de, ja, ko). Two speakers per dialogue.
- `output/report.jsonl` lists every dialogue; `review` means some chunk never passed and should be listened to.
- Thresholds were tuned on English clinical dialogues. For a new kind of material, run a small batch first and listen to a few `pass` and
  `fail` chunks before trusting them.
