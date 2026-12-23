# Воспроизведение E0-01

[English](README.md) · [Исследование](../README.ru.md) · [Методика](../methodology.ru.md)

## Пересчёт опубликованных сравнений

В каталоге **E0-01** выполните команды в отдельном окружении Python. После установки NumPy проверка работает без GPU, весов и сети. Указаны проверенные версии зависимостей. Используйте совместимую версию Python.

```powershell
python -m pip install numpy==2.4.4
python reproduction/verify.py
```

Ожидаемая строка `Both series verified.` Скрипт проверяет [контрольные суммы](../data/SHA256SUMS), расписание 192 прогонов каждой серии, 128 интервалов на запуск, парные оценки, интервалы, счётчики передач и согласованность записанных хешей выходов. Для повторного построения двуязычных графиков установите `matplotlib==3.10.8` и выполните `python reproduction/figures.py`.

В каждой серии [длительности шагов](../data/cold/steps.csv) в нс и [наблюдения](../data/cold/observations.csv) связаны по run_id. Строки R общие. `h2d` обозначает байты по запросу, `early` раннюю загрузку, `d2d` дополнительные байты внутри GPU. Счётчики хостового обработчика в A/R недоступны даже там, где записан ноль. Временные шкалы приведены в мкс от запроса слоя 0 в каждом запуске. Отрицательные значения означают отсутствие события. Публикуем тестовые запросы, обработанные измерения и хеши. Для независимой сверки исходных логитов и маршрутов потребуется повторный запуск модели.

## Повторение на оборудовании

Стенд рассчитан на зафиксированную сборку Windows. Откройте x64 Developer PowerShell в каталоге **E0-01**. Нужны MSVC 14.44, CMake 4.2.3, Ninja, Git, Python с обеими зависимостями, драйвер NVIDIA, CUDA Toolkit 12.9 и заданная CUDA_PATH. Сборка для sm_86. Выполняйте команды по одной в новой оболочке. При ошибке или расхождении сверки остановитесь. Запуск Python с -O отключает проверки. Подготовка загружает llama.cpp и веса объёмом 4,21 ГБ и создаёт ссылку на установленный инструментарий в новой временной папке. Для llama.cpp приложен [текст лицензии MIT](llama.cpp-LICENSE.txt).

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

Сохраняйте порядок и имена запусков. Контроллер ссылается на ранее полученные выходы S01. Перед запуском требуется от 5,5 ГиБ доступной RAM и 4 ГиБ свободной VRAM, для R от 6 200 МиБ VRAM. В исходной первой серии было включено штатное заполнение кэша. Перед добавлением диагностических событий скрипт сохраняет измеренные бинарные файлы. Следуйте [протоколу](../methodology.ru.md) и не используйте повторно каталоги запусков.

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

Проверьте `analysis/cold` и `analysis` в новой папке стенда. Сохраните журнал и фактические настройки. В опубликованных скриптах сохранена логика измерений, изменены пути сборки и сокращён файл параметров. Пересчёт на опубликованных данных проверен. Полный цикл по этим инструкциям на второй машине пока не проверялся.
