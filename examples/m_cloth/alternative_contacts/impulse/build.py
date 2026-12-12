"""Build the contact-space solver in a separate nanobind domain and build tree."""
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BUILD = ROOT / "build" / "cloth_contact_impulse"
SOURCE = BUILD / "source" / "cloth_mj"
LIB = BUILD / "lib"


def replace_once(content, old, new):
    if content.count(old) != 1:
        raise RuntimeError(f"Expected a single insertion point for {old!r}")
    return content.replace(old, new)


def build(variant="diagonal"):
    build_dir = BUILD if variant=="diagonal" else ROOT/"build"/"cloth_contact_impulse_trace"
    source_dir = build_dir/"source"/"cloth_mj"
    lib_dir = build_dir/"lib"
    module_name = "_cloth_impulse_native" if variant=="diagonal" else "_cloth_impulse_trace_native"
    source = ROOT / "cpp" / "cloth_mj"
    shutil.copytree(source, source_dir, dirs_exist_ok=True)
    fem = source_dir.parent / "fem"
    if not fem.exists():
        fem.symlink_to(ROOT / "cpp/fem", target_is_directory=True)

    step_path = source_dir / "src/mj.cpp"
    native = step_path.read_text()
    begin = native.index("    // pattern blocks for self-contacts", native.index("StepInfo Engine::step("))
    end = native.index("    // forces of the cloth on the geoms", begin)
    step_path.write_text(native[:begin] + (HERE / "impulse_step.inc").read_text() + native[end:])
    if variant=="trace":
        shutil.copy2(HERE/"trace_preconditioner.hpp",source_dir/"src")
        step_path.write_text('#include "mj.hpp"\n#include "trace_preconditioner.hpp"\n'+step_path.read_text())
    header = source_dir / "src/mj.hpp"
    header.write_text(replace_once(header.read_text(), "    int threads = 1;", """    int threads = 1;
    int last_krylov_iterations = 0;
    int last_trace_dofs = 0;
    int max_krylov_iterations = 300;
    double krylov_rtol = 1e-5;
    double last_stationarity = 0;
    double last_decrement = 0;
    double last_inner_residual = 0;"""))
    binding_path = source_dir / "src/module.cpp"
    binding = replace_once(binding_path.read_text(), "NB_MODULE(_cloth_mj_native", f"NB_MODULE({module_name}")
    marker = '        .def_rw("threads", &Engine::threads)'
    bindings = [
        '.def_ro("last_trace_dofs", &Engine::last_trace_dofs)',
        '.def_ro("last_krylov_iterations", &Engine::last_krylov_iterations)',
        '.def_rw("max_krylov_iterations", &Engine::max_krylov_iterations)',
        '.def_rw("krylov_rtol", &Engine::krylov_rtol)',
        '.def_ro("last_stationarity", &Engine::last_stationarity)',
        '.def_ro("last_decrement", &Engine::last_decrement)',
        '.def_ro("last_inner_residual", &Engine::last_inner_residual)',
    ]
    binding_path.write_text(replace_once(binding, marker, marker + "\n        " + "\n        ".join(bindings)))
    cmake_path = source_dir / "CMakeLists.txt"
    cmake = cmake_path.read_text().replace("_cloth_mj_native", module_name)
    cmake_path.write_text(replace_once(cmake, "NB_STATIC src/", f"NB_STATIC NB_DOMAIN {module_name} src/"))
    if variant=="trace":
        with cmake_path.open('a') as file:
            file.write(f'\ntarget_compile_definitions({module_name} PRIVATE IMPULSE_TRACE)\n')
    subprocess.run(["cmake", "-S", str(source_dir), "-B", str(lib_dir), f"-DPython_EXECUTABLE={sys.executable}",
                    f"-DCLOTH_MJ_EIGEN_DIR={ROOT}/build/fem_native/_deps/eigen-src", "-DCMAKE_BUILD_TYPE=Release"], check=True)
    subprocess.run(["cmake", "--build", str(lib_dir), "-j4"], check=True)


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=("diagonal","trace"),default="diagonal")
    build(parser.parse_args().variant)
