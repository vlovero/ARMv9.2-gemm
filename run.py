import argparse
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd=None):
    print(f"$ {' '.join(str(c) for c in cmd)}")
    result = subprocess.run(cmd, cwd=cwd)
    if result.returncode != 0:
        sys.exit(f"Command failed with exit code {result.returncode}")


def on_off(flag: bool) -> str:
    return "ON" if flag else "OFF"


def main():
    p = argparse.ArgumentParser(
        description="CMake build wrapper for SME_GEMM",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Paths / build config
    p.add_argument("--source-dir", type=Path, default=Path("."),
                   help="Source directory")
    p.add_argument("--build-dir", type=Path, default=Path("build"),
                   help="Build directory")
    p.add_argument("--install-prefix", type=Path, default=Path("install"),
                   help="Install prefix (CMAKE_INSTALL_PREFIX)")
    p.add_argument("--build-type", default="Release",
                   choices=["Debug", "Release", "RelWithDebInfo", "MinSizeRel"])
    p.add_argument("-j", "--jobs", type=int, default=None,
                   help="Parallel build jobs")
    p.add_argument("--generator", default=None,
                   help="CMake generator (e.g. Ninja, 'Unix Makefiles')")
    p.add_argument("--cmake", default="cmake",
                   help="Path to cmake executable")
    p.add_argument("--cxx-compiler", default=None,
                   help="Override CMAKE_CXX_COMPILER")

    # Project toggles
    p.add_argument("--shared", action="store_true",
                   help="Build shared library (BUILD_SHARED_LIBS=ON)")
    p.add_argument("--openmp", action="store_true",
                   help="Enable OpenMP")
    p.add_argument("--build-benchmarks", action="store_true",
                   help="Build benchmark executables")
    p.add_argument("--build-tests", action="store_true",
                   help="Build test executables")

    # External BLAS for benchmarks
    p.add_argument("--external-blas", action="store_true",
                   help="Use find_package(BLAS) to link benchmarks against an external "
                        "BLAS library instead of the internal sme_gemm library")
    p.add_argument("--blas-vendor", default=None,
                   help="Specify BLAS vendor to help find_package(BLAS) (e.g. OpenBLAS, Intel10_64lp)")
    p.add_argument("--blas-libraries", default=None,
                   help="Manually specify BLAS library path(s) to bypass find_package search "
                        "(e.g. '/opt/openblas/lib/libopenblas.so')")
    p.add_argument("--blas-include-dirs", default=None,
                   help="Manually specify include dirs for the external BLAS headers")

    # Discovery / toolchain
    p.add_argument("--cmake-prefix-path", default=None,
                   help="Semicolon-separated CMAKE_PREFIX_PATH for find_package "
                        "(e.g. where google-benchmark / BLAS is installed)")
    p.add_argument("--benchmark-dir", default=None,
                   help="Path to Google Benchmark CMake config directory or build tree "
                        "(sets benchmark_DIR for find_package)")

    # Actions
    p.add_argument("--clean", action="store_true",
                   help="Remove build dir before configuring")
    p.add_argument("--configure-only", action="store_true",
                   help="Only run the configure step")
    p.add_argument("--no-build", action="store_true",
                   help="Skip build step (implies --configure-only behaviour)")
    p.add_argument("--install", action="store_true",
                   help="Run cmake --install after build")
    p.add_argument("--run-tests", action="store_true",
                   help="Run ctest after build (requires --build-tests)")
    p.add_argument("--verbose", action="store_true",
                   help="Verbose build output")

    args = p.parse_args()

    # ------------------------------------------------------------------
    # Clean
    # ------------------------------------------------------------------
    if args.clean and args.build_dir.exists():
        print(f"Cleaning {args.build_dir}")
        shutil.rmtree(args.build_dir)
    args.build_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Configure
    # ------------------------------------------------------------------
    cfg = [
        args.cmake,
        "-S", str(args.source_dir),
        "-B", str(args.build_dir),
        f"-DCMAKE_BUILD_TYPE={args.build_type}",
        f"-DCMAKE_INSTALL_PREFIX={args.install_prefix}",
        f"-DBUILD_SHARED_LIBS={on_off(args.shared)}",
        f"-DUSE_OPENMP={on_off(args.openmp)}",
        f"-DSME_GEMM_BUILD_BENCHMARKS={on_off(args.build_benchmarks)}",
        f"-DSME_GEMM_BUILD_TESTS={on_off(args.build_tests)}",
        f"-DSME_GEMM_USE_EXTERNAL_BLAS={on_off(args.external_blas)}",
    ]

    if args.generator:
        cfg += ["-G", args.generator]
    if args.cxx_compiler:
        cfg.append(f"-DCMAKE_CXX_COMPILER={args.cxx_compiler}")
    if args.cmake_prefix_path:
        cfg.append(f"-DCMAKE_PREFIX_PATH={args.cmake_prefix_path}")
    if args.benchmark_dir:
        cfg.append(f"-Dbenchmark_DIR={args.benchmark_dir}")
    if args.blas_vendor:
        cfg.append(f"-DSME_GEMM_BLAS_VENDOR={args.blas_vendor}")
    if args.blas_libraries:
        cfg.append(f"-DSME_GEMM_BLAS_LIBRARIES={args.blas_libraries}")
    if args.blas_include_dirs:
        cfg.append(f"-DSME_GEMM_BLAS_INCLUDE_DIRS={args.blas_include_dirs}")

    run(cfg)

    if args.configure_only or args.no_build:
        return

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    build = [args.cmake, "--build", str(args.build_dir)]
    if args.jobs:
        build += ["--", f"-j{args.jobs}"]
    if args.verbose:
        build.append("--verbose")
    run(build)

    # ------------------------------------------------------------------
    # Install
    # ------------------------------------------------------------------
    if args.install:
        run([args.cmake, "--install", str(args.build_dir)])

    # ------------------------------------------------------------------
    # Test
    # ------------------------------------------------------------------
    if args.run_tests:
        if not args.build_tests:
            print("warning: --run-tests requires --build-tests", file=sys.stderr)
        else:
            test_cmd = [args.cmake, "--build", str(args.build_dir),
                        "--target", "test"]
            if args.verbose:
                test_cmd += ["--", "--output-on-failure"]
            run(test_cmd)


if __name__ == "__main__":
    main()
