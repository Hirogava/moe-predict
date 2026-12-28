# E0-04 · Как повторить расчёты

[English](README.md) · [Этап E0](../../README.ru.md) · [Обзор](../README.ru.md) · [Методика](../methodology.ru.md) · [Результаты](../results.ru.md) · [Журнал](../journal.ru.md)

Выполняйте команды из папки опыта, на уровень выше этого файла. Использованы Python 3.14 и NumPy 2.4.4. Matplotlib 3.10.8 нужна только для двух команд построения графиков. Проверки Python должны быть включены.

~~~shell
python reproduction/verify.py
python reproduction/figures.py
python reproduction/figures.py --ru
~~~

[Скрипт](verify.py) проверяет [контрольные суммы](../data/SHA256SUMS), порядок, 59 392 [интервала в нс](../data/steps.csv), защиту слотов, выбор, 120 сравнений, устойчивость и 73 записи хешей выходов. [Индекс](../data/trace_index.csv) связывает запуски с [массивами](../data/traces.npz) по SHA-256. Размерность ID и слотов (160,16,8), решений (160,16,2,4). Последние поля означают ID, слот, статус (0 нет, 1 отправлен, 2 текущий конфликт, 3 промежуточный конфликт) и готовность. Для A внутренних счётчиков нет. W в расписании соответствует J на этом стенде.

Полные логиты, системные журналы, исполняемые файлы и веса остаются локально. Автономная проверка сопоставляет записанные хеши выходов. Для повторного сравнения тензоров и новых показаний оборудования нужен новый запуск. Исходный протокол сохранён побайтно в текстовом файле. Его относительные ссылки описывают рабочую папку лаборатории.

## Новый запуск на оборудовании

Нужны Windows, RTX 3060, драйвер NVIDIA, CUDA Toolkit 12.9 с переменной CUDA_PATH, CMake 4.2.3, Ninja, Git и x64 Developer PowerShell для MSVC 14.44. Перед запуском требуется от 5,5 ГиБ доступной RAM и от 4 ГиБ VRAM. Команды загружают llama.cpp и модель в новую временную папку. При ошибке остановите серию. Сохраните папку для анализа.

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

В лаборатории повторно использовали объекты Ninja. Публичная инструкция предусматривает сборку с нуля. На чистой копии сверены исходники кэша, CUDA, CMake, программы замеров и заголовка. Пересчёт проверен. Новую сборку и замеры на другом компьютере не выполняли.
