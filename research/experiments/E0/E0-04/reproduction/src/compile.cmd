@echo off
setlocal
set "E0_SRC=%~dp0."
where cl.exe >nul || exit /b 1
set "CUDA_PATH=%CD%\tools\cuda"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set "CUDACXX=%CUDA_PATH%\bin\nvcc.exe"
nvcc --version
cmake -G Ninja -B build -S engine -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86-real "-DCUDAToolkit_ROOT=%CUDA_PATH%" -DGGML_CUDA=ON -DGGML_CUDA_FA=OFF -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=ON -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DBUILD_SHARED_LIBS=ON
if errorlevel 1 exit /b 1
cmake --build build --target %1 --parallel 4
exit /b %errorlevel%
