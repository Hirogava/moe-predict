# Reproduce E0-02

[На русском](README.ru.md) · [Study](../README.md) · [Methods](../methodology.md) · [Report](../results.md)

## Recompute without a GPU

Start in E0-02 with an isolated Python environment. No network or model is required once NumPy is installed. Keep assertions enabled throughout.

~~~powershell
python -m pip install numpy==2.4.4
python reproduction/verify.py
~~~

The expected final line is below. The script checks [digests](../data/SHA256SUMS), schedule, step intervals, agreement of recorded output hashes, slot protection and paired estimates. Install matplotlib==3.10.8 and run `python reproduction/figures.py` for the plots.

`Verified E0-02: 240 runs, 30720 intervals, traces and paired estimates.`

Join [durations](../data/steps.csv) in ns to [observations](../data/observations.csv) by run_id. Host bytes equal h2d plus early. The d2d field counts extra buffer copies. Host path counters are unavailable in A. The [NumPy archive](../data/traces.npz) deduplicates matching traces per prompt across all 160 steps and 16 layers. Suffixes ids and slots contain eight indices and slots. D, E, F store next-layer pairs (expert + 1, slot + 1) at the source layer. Two zeros mean skip. To independently regenerate logits, repeat the model runs.

## Repeat on hardware

This research harness targets Windows, RTX 3060 (sm_86) and CUDA Toolkit 12.9. Start in E0-02 in an x64 Developer PowerShell with MSVC 14.44, CMake 4.2.3, Ninja, Git, Python with NumPy, NVIDIA driver and CUDA_PATH set. Admission requires 5.5 GiB RAM and 4 GiB VRAM free. These commands create a fresh temporary directory, link the installed toolkit and download [llama.cpp](llama.cpp-LICENSE.txt) and a 4.21 GB model. Run one command at a time. Stop on any failure. Preserve the series names.

~~~powershell
$study = (Get-Location).Path
$lab = Join-Path $env:TEMP ("moe-e0-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $lab | Out-Null
Copy-Item -Recurse reproduction/src, data/inputs -Destination $lab
Set-Location $lab
New-Item -ItemType Directory -Path tools,models,logs,runs,routes,analysis | Out-Null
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
python src/instrument.py
.\src\compile.cmd e0
python -u src/experiment.py smoke s1
python -u src/experiment.py prep p1
python -u src/series.py main1 1 48
python src/configuration.py main1
python src/analyze.py
python src/confirm.py verify1
~~~

Inspect analysis for tables and runs for raw records. For publication we made paths self-contained and shared the statistics code. We compared the generated handler, runner and header with the measured sources. The full fresh build and measurement sequence has yet to be verified on another machine.
