# E0-03.1 · Как повторить расчёты

[English](README.md) · [Этап E0](../../README.ru.md) · [Обзор](../README.ru.md) · [Методика](../methodology.ru.md) · [Результаты](../results.ru.md) · [Журнал](../journal.ru.md)

Выполняйте команды из папки опыта, на уровень выше этого файла. Использованы Python 3.14 и NumPy 2.4.4. Matplotlib 3.10.8 нужна только для двух команд построения графиков. Проверки Python должны быть включены.

~~~shell
python reproduction/verify.py
python reproduction/figures.py
python reproduction/figures.py --ru
~~~

Ожидаемая последняя строка проверки `OK 49152 step intervals`. [Скрипт](verify.py) сверяет [контрольные суммы](../data/SHA256SUMS), расписание, защиту слотов и парные оценки по 384 запускам. [Время шага](../data/steps.csv) задано в наносекундах, ключ run_id. После сверки хешей каждого запуска сохранили по одной [трассе](../data/traces.npz) на запрос. Первые две оси соответствуют 160 шагам и 16 слоям. На последней оси восемь ID, восемь слотов или пара (эксперт + 1, слот + 1). Два нуля означают пропуск. У выходов можно сверить хеши. Полные логиты, системные журналы, бинарные файлы программы и веса не публикуются.

## Новый запуск на оборудовании

Нужны Windows, RTX 3060, драйвер NVIDIA, CUDA Toolkit 12.9 с переменной CUDA_PATH, CMake 4.2.3, Ninja, Git и x64 Developer PowerShell для MSVC 14.44. Перед запуском требуется от 5,5 ГиБ доступной RAM и от 4 ГиБ VRAM. Команды загружают llama.cpp и модель в новую временную папку. При ошибке остановите серию. Сохраните папку для анализа.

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

Публичный скрипт собирает стенд с нуля. В лаборатории использовались ранее собранные объекты Ninja. Сгенерированный код кэша и CUDA, программа измерений и заголовки побайтно совпали с исходниками опыта. Контроллер проверяет завершение записи CSV вне таймера. Пересчёт по опубликованным данным проверен. Новую сборку и замеры на втором компьютере не повторяли.
