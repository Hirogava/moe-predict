# E0-03.1 · Reproduce the results

[На русском](README.ru.md) · [Stage E0](../../README.md) · [Overview](../README.md) · [Methods](../methodology.md) · [Results](../results.md) · [Lab notes](../journal.md)

Start in the study directory, one level above this file. We used Python 3.14 and NumPy 2.4.4. Matplotlib 3.10.8 is optional for the two chart commands. Keep Python assertions enabled.

~~~shell
python reproduction/verify.py
python reproduction/figures.py
python reproduction/figures.py --ru
~~~

Expected last line of the verifier: `OK 49152 step intervals`. The [verifier](verify.py) checks [file digests](../data/SHA256SUMS), the schedule, slot protection and paired estimates for 384 runs. [Step durations](../data/steps.csv) are nanoseconds, keyed by run_id. Each [trace](../data/traces.npz) is stored once per prompt after checking individual digests. The first axes span 160 steps and 16 layers. The final axis contains eight IDs, eight slots or a decision pair (expert + 1, slot + 1). Two zeros mean skip. Output hashes allow equality checks. Raw logits, system logs, binaries and weights stay outside this release.

## Fresh hardware run

Use an x64 Developer PowerShell for MSVC 14.44 with Windows, an RTX 3060, NVIDIA driver, CUDA Toolkit 12.9 (CUDA_PATH set), CMake 4.2.3, Ninja and Git. Allow at least 5.5 GiB free RAM and 4 GiB free VRAM before launch. The following commands download llama.cpp and the model to a fresh scratch directory. Stop at any error. Keep the directory for inspection.

~~~powershell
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
python src/prepare.py
if ($LASTEXITCODE) { throw "Preparation failed" }
.\src\compile.cmd e0
if ($LASTEXITCODE) { throw "Build failed" }
python -u src/experiment.py screen
python src/analyze.py T2
python -u src/experiment.py rest
python src/analyze.py select
python -u src/experiment.py final
python src/analyze.py all
python src/diagnostics.py
python src/crosscheck.py --full
~~~

The public preparation script uses a clean build instead of reusing local Ninja objects. The generated cache and CUDA code, runner and headers matched the measured sources byte for byte. The controller checks CSV completion after timing. We verified the offline replay. We have not repeated this fresh build and benchmark on a second machine.
