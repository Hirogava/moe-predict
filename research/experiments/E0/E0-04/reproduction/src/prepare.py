"""Apply the E0 hooks only to the clean pinned checkout in the lab."""
from pathlib import Path
import subprocess as sp, sys
base=Path('engine')
here=Path(__file__).parent
def readrel(path):
    assert sp.check_output(['git','-C','engine','rev-parse','HEAD'],text=True).strip()=='50f577f42b3af918376c551880d189300f94dacb'
    return sp.check_output(['git','-C','engine','show','HEAD:'+path]).decode()
def write(path,body):
    if '--syntax' in sys.argv:
        if path.endswith('cache.cpp'):Path('logs/try.cpp').write_text(body,encoding='utf8')
        return
    p=base/path
    assert p.read_text(encoding='utf8') in (readrel(path),body),path
    p.write_text(body,encoding='utf8',newline='\n')
def once(body,find,rep):
    assert body.count(find)==1,find
    return body.replace(find,rep)
p='ggml/src/ggml-cuda/ggml-cuda.cu'
write(p,readrel(p)+r'''
extern "C" __declspec(dllexport) cudaStream_t e0_active_stream(ggml_backend_t b) {
    return static_cast<ggml_backend_cuda_context *>(b->context)->stream();
}
''')
p='src/llama-moe-cache.cpp'
write(p,(here/'llama-moe-cache.cpp').read_text(encoding='utf8'))
p='CMakeLists.txt'
write(p,readrel(p)+'''
find_package(CUDAToolkit REQUIRED)
set_property(SOURCE src/llama-moe-cache.cpp TARGET_DIRECTORY llama APPEND PROPERTY INCLUDE_DIRECTORIES "$ENV{E0_SRC}" "${CUDAToolkit_INCLUDE_DIRS}")
target_link_libraries(llama PRIVATE "$<TARGET_LINKER_FILE:ggml-cuda>" "${CUDA_CUDART}")
add_dependencies(llama ggml-cuda)
add_executable(e0 "$ENV{E0_SRC}/runner.cpp")
target_compile_features(e0 PRIVATE cxx_std_17)
target_compile_options(e0 PRIVATE /utf-8)
target_link_libraries(e0 PRIVATE llama ggml ggml-base ggml-cpu CUDA::cudart psapi)
''')
