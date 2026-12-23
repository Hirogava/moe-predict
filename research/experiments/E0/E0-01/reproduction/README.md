# Reproduce E0-01

[На русском](README.ru.md) · [Study](../README.md) · [Methods](../methodology.md)

## Recompute the published comparisons

From the **E0-01** directory in an isolated Python environment, run the following. The check needs no GPU, model or network after NumPy is installed. We tested the listed dependency versions. Use a Python version supported by these packages.

```powershell
python -m pip install numpy==2.4.4
python reproduction/verify.py
```

Expect `Both series verified.` The script checks [data checksums](../data/SHA256SUMS), the 192-run schedule per series, 128 intervals per run, paired prompt estimates, percentile intervals, transfer counts and consistency of recorded output hashes. Install `matplotlib==3.10.8` and run `python reproduction/figures.py` to regenerate the two bilingual plots.

Each series has [step durations](../data/cold/steps.csv) in ns and [observations](../data/cold/observations.csv) keyed by run_id. R rows are shared. `h2d` is on-demand bytes, `early` is prefetched bytes and `d2d` is extra GPU copy bytes. Host counters in A/R are unavailable even where encoded as zero. Timeline CSVs use µs relative to each run's layer 0 request. Negative event values denote absent events. Only test prompts, derived measurements and hashes are published. To verify original logits and routes independently, run the model again.

## Repeat the hardware experiment

This is a research harness tied to the pinned Windows build. Start in **E0-01** in an x64 Developer PowerShell with MSVC 14.44, CMake 4.2.3, Ninja, Git, Python with both dependencies, NVIDIA driver, CUDA Toolkit 12.9 and CUDA_PATH set. The build targets sm_86. Use a fresh shell and run one command at a time. Stop if a command fails or a correctness check diverges. Do not use Python -O. Setup downloads llama.cpp and the 4.21 GB model and links the installed toolkit into a new temporary directory. The [upstream MIT notice](llama.cpp-LICENSE.txt) covers llama.cpp.

```powershell
$study = (Get-Location).Path
$lab = Join-Path $env:TEMP ("moe-e0-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $lab | Out-Null
Copy-Item -Recurse reproduction/src, data/inputs -Destination $lab
Set-Location $lab
New-Item -ItemType Directory -Path tools,models,logs,runs,routes,analysis,stock | Out-Null
New-Item -ItemType Junction -Path tools/cuda -Target $env:CUDA_PATH | Out-Null
git clone --no-checkout https://github.com/ggml-org/llama.cpp.git engine
git -C engine checkout --detach 50f577f42b3af918376c551880d189300f94dacb
$m = (Get-Content inputs/stand.json -Raw | ConvertFrom-Json).model
$url = $m.repository + "/resolve/" + $m.revision + "/" + $m.file
$file = Join-Path models $m.file
curl.exe -fL --retry 3 -o $file $url
if ($LASTEXITCODE) { throw "Download failed" }
$digest = (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash
if ($digest -ne $m.expected_sha256) { throw "GGUF checksum mismatch" }
$digest | Set-Content logs/model.sha256 -Encoding ascii
.\src\compile.cmd llama
Copy-Item build/bin/*.dll stock
python src/instrument.py
.\src\compile.cmd e0
Copy-Item build/bin/e0.exe stock
```

The order and names matter. The controller references earlier S01 outputs. Keep at least 5.5 GiB system memory and 4 GiB VRAM free for admission, 6,200 MiB free VRAM for R. The original measurements used the default enabled cache fill first. The timeline script preserves the measured binaries before adding diagnostic events. Run [the protocol](../methodology.md) without reusing run directories.

```powershell
$env:LLAMA_MOE_CACHE_WARMUP = "1"
$env:E0_MEASURED = "0"
python src/work.py smoke s2
python src/work.py stock stock1 s2
python src/work.py tune t1
python src/work.py prep p1
python src/work.py reference r1
python src/work.py eligible eq1
python src/series.py pilot1 1 48
python src/analysis.py r1
python src/audit.py
python src/timeline.py
.\src\compile.cmd e0
python src/work.py timeline d1
python src/draw_diag.py
python src/timeline.py --restore
.\src\compile.cmd e0
$env:LLAMA_MOE_CACHE_WARMUP = "0"
$env:E0_MEASURED = "1"
python src/work.py smoke s3
python src/series.py cold1 1 48 -cold
python src/analysis.py r1 --cold
python src/audit.py --cold
python src/verify_logs.py
$env:E0_MEASURED = "0"
python src/timeline.py --cold
.\src\compile.cmd e0
python src/work.py timeline d2
python src/draw_diag.py --cold
python src/timeline.py --cold --restore
.\src\compile.cmd e0
```

Inspect `analysis/cold` and `analysis` in the new lab. Keep the protocol log and actual settings. The published scripts preserve the measurement logic with portable build paths and a reduced manifest. Recalculation was tested on the published data. The portable setup itself has not been tested end to end on a second machine.
