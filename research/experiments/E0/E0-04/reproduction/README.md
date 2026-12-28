# E0-04 · Reproduce the results

[На русском](README.ru.md) · [Stage E0](../../README.md) · [Overview](../README.md) · [Methods](../methodology.md) · [Results](../results.md) · [Lab notes](../journal.md)

Start in the study directory, one level above this file. We used Python 3.14 and NumPy 2.4.4. Matplotlib 3.10.8 is optional for the two chart commands. Keep Python assertions enabled.

~~~shell
python reproduction/verify.py
python reproduction/figures.py
python reproduction/figures.py --ru
~~~

The [verifier](verify.py) checks [digests](../data/SHA256SUMS), order, 59,392 [step durations in ns](../data/steps.csv), slot protection, selection, 120 comparisons, robustness and 73 output hash records. The [index](../data/trace_index.csv) maps runs to deduplicated [arrays](../data/traces.npz) by SHA-256. IDs and slots have shape (160,16,8). Decisions have shape (160,16,2,4). The last fields are ID, slot, status (0 absent, 1 sent, 2 active conflict, 3 intermediate conflict) and readiness. A lacks internal counters. W in the schedule is J on this machine.

Full logit arrays, system logs, binaries and weights stay local. The offline check verifies the recorded output hashes for equality. Repeating tensor comparisons or obtaining fresh hardware readings requires a new run. The original protocol is preserved byte for byte as a text file. Its relative references describe the lab directory.

## Fresh hardware run

Use an x64 Developer PowerShell for MSVC 14.44 with Windows, an RTX 3060, NVIDIA driver, CUDA Toolkit 12.9 (CUDA_PATH set), CMake 4.2.3, Ninja and Git. Allow at least 5.5 GiB free RAM and 4 GiB free VRAM before launch. The following commands download llama.cpp and the model to a fresh scratch directory. Stop at any error. Keep the directory for inspection.

~~~powershell
$lab = Join-Path $env:TEMP ("moe-e0-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $lab | Out-Null
Copy-Item -Recurse reproduction/src, data/inputs -Destination $lab
Copy-Item data/protocol.ru.txt -Destination (Join-Path $lab protocol.md)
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
python src/prepare.py
if ($LASTEXITCODE) { throw "Preparation failed" }
.\src\compile.cmd e0
if ($LASTEXITCODE) { throw "Build failed" }
python -u src/calibrate.py c1
python -u src/series.py S
python src/analyze.py select
python src/crosscheck.py --screen
python -u src/series.py V
python src/analyze.py all
python src/crosscheck.py --full
python src/diagnostics.py
python src/mechanism.py
python src/robustness.py
~~~

The lab reused Ninja objects. The public recipe builds from scratch. Cache, CUDA, CMake, runner and header sources matched the lab in a clean preparation check. We verified offline analysis. A fresh build and timings on another PC have not been tested.
