# Повторение E0-02

[English](README.md) · [К опыту](../README.ru.md) · [Методика](../methodology.ru.md) · [Отчёт](../results.ru.md)

## Пересчёт без GPU

Из папки E0-02 в отдельном окружении Python выполните следующие команды. После установки NumPy сеть и модель для пересчёта не нужны. Не отключайте проверки флагом -O.

~~~powershell
python -m pip install numpy==2.4.4
python reproduction/verify.py
~~~

Ожидаемый итог проверки приведён ниже. Скрипт проверяет [контрольные суммы](../data/SHA256SUMS), расписание, все интервалы, совпадение записанных хешей, решения защиты и парные оценки. Для графиков установите matplotlib==3.10.8 и выполните `python reproduction/figures.py`.

`Verified E0-02: 240 runs, 30720 intervals, traces and paired estimates.`

В [длительностях](../data/steps.csv) и [наблюдениях](../data/observations.csv) ключом служит run_id. Интервалы в наносекундах. Сумма h2d и early даёт байты из RAM, d2d учитывает дополнительные копии из буфера. В A счётчики хостового пути недоступны. [Массивы NumPy](../data/traces.npz) хранят по одной копии совпадающих трасс каждого запроса за 160 шагов и 16 слоёв. Суффиксы ids и slots обозначают восемь индексов и слотов. D, E, F содержат пары «эксперт + 1, слот + 1» для следующего слоя. Два нуля означают пропуск. Для независимого получения самих логитов требуется запуск модели.

## Повтор на оборудовании

Стенд рассчитан на Windows, RTX 3060 (sm_86) и CUDA Toolkit 12.9. Начните в папке E0-02 в x64 Developer PowerShell с MSVC 14.44, CMake 4.2.3, Ninja, Git, Python с NumPy, драйвером NVIDIA и заданной CUDA_PATH. Понадобятся минимум 5,5 ГиБ свободной RAM и 4 ГиБ свободной VRAM при допуске. Команды создают отдельный временный каталог, подключают установленную CUDA через ссылку и скачивают [llama.cpp](llama.cpp-LICENSE.txt) и модель размером 4,21 ГБ. Выполняйте по одной команде. При любой ошибке остановитесь. Сохраните имена серий.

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

Таблицы появятся в analysis, подробные записи в runs. Для публикации мы перенесли пути в один каталог и выделили общий расчёт статистики. Сверили исходники обработчика, приложения и заголовка с измеренной сборкой. Полный цикл новой сборки и замеров на другой машине не проверяли.
