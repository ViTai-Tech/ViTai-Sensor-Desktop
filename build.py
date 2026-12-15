#!/usr/bin/env python3
"""Build script for ViTaiStudio - auto-detects Windows/Linux."""

import importlib.util
import re
import sys
import platform
import subprocess
import zipfile
from pathlib import Path


# 项目根目录，即 build.py 所在目录
PROJECT_ROOT = Path(__file__).resolve().parent

# 构建信息输出文件
BUILD_INFO_FILE = PROJECT_ROOT / "app" / "build_info.py"

# SDK wheel 中需要显式 collect 的包。
# vitai_marker 通过 ctypes 按 __file__ 拼路径加载 libtracking.so，
# PyInstaller 无法静态发现该数据文件，必须显式收集。
SDK_PACKAGE_ALLOWLIST = {"pyvitaisdk", "vitai_marker"}

# SDK wheel 实际提供的 Python 导入模块名。发行包名（wheel 文件名前缀）
# 可能随 SDK 版本变化（pyvitaisdk4bc / pyvitaisdk4lh 等），但导入模块名
# 保持在有限集合内，因此从 wheel 内容识别即可兼容新的发行包。
SDK_MODULES = ("pyvitaisdk", "bcvts_gel")


def _inspect_sdk_wheel(wheel):
    """Return (distribution, module) for an SDK wheel, otherwise None."""
    try:
        with zipfile.ZipFile(wheel) as archive:
            names = archive.namelist()
            metadata_name = next(
                (
                    name for name in names
                    if name.endswith(".dist-info/METADATA")
                ),
                None,
            )
            if metadata_name is None:
                return None
            metadata = archive.read(metadata_name).decode(
                "utf-8", "replace"
            )
            top_levels = {
                name.split("/", 1)[0] for name in names if "/" in name
            }
    except (OSError, zipfile.BadZipFile):
        return None

    distribution = next(
        (
            line.split(":", 1)[1].strip()
            for line in metadata.splitlines()
            if line.startswith("Name:")
        ),
        "",
    )
    if not distribution:
        return None

    module = (
        distribution
        if distribution in SDK_MODULES and distribution in top_levels
        else next(
            (name for name in SDK_MODULES if name in top_levels),
            None,
        )
    )
    if module is None:
        return None
    return distribution, module


def get_git_branch():
    """
    获取当前项目的 Git 分支。

    正常分支示例:
        dev-1.0.1
        dev/1.0.1

    detached HEAD:
        回退为短 commit SHA，例如 a1b2c3d

    Git 不可用或执行失败:
        unknown
    """
    try:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        if branch:
            return branch

        # detached HEAD 状态，尝试使用短 commit SHA
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

        return commit or "unknown"

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        OSError,
    ):
        return "unknown"


def get_git_commit_id():
    """获取当前 commit id 的后 6 位，Git 不可用时返回 unknown。"""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit[-6:] if commit else "unknown"
    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
        OSError,
    ):
        return "unknown"


def get_app_version(git_branch):
    """
    从 Git 分支名中提取应用版本号。

    支持:
        dev-1.0.1   -> 1.0.1
        dev/1.0.1   -> 1.0.1
        dev_1.0.1   -> 1.0.1

    也兼容其他包含标准语义版本号的分支，例如:
        release-1.2.3       -> 1.2.3
        BC/dev-1.0.13       -> 1.0.13
        feature/test-2.3.4  -> 2.3.4

    如果无法从分支名提取版本号，则返回:
        unknown
    """
    if not git_branch or git_branch == "unknown":
        return "unknown"

    # 匹配 x.y.z 形式的版本号。
    #
    # 示例:
    # dev-1.0.1      -> 1.0.1
    # BC/dev-1.0.13  -> 1.0.13
    match = re.search(
        r"(?<!\d)(\d+\.\d+\.\d+)(?!\d)",
        git_branch,
    )

    if match:
        return match.group(1)

    return "unknown"


def get_wheel_path():
    """Select exactly one SDK wheel matching the current platform."""
    wheel_dir = PROJECT_ROOT / "wheel"
    if sys.platform == "win32":
        platform_tag = "win_amd64"
    elif sys.platform.startswith("linux"):
        platform_tag = "linux_x86_64"
    else:
        raise RuntimeError(f"Unsupported platform: {sys.platform}")

    candidates = sorted(
        path
        for path in wheel_dir.glob(f"*-py3-none-{platform_tag}.whl")
        if path.is_file()
    )
    wheels = [
        path
        for path in candidates
        if _inspect_sdk_wheel(path) is not None
    ]
    if len(wheels) != 1:
        raise RuntimeError(
            f"Expected exactly one {platform_tag} SDK wheel in {wheel_dir}; "
            f"found: {[path.name for path in wheels]}. "
            f"All wheels: {[path.name for path in candidates]}. "
            "Move unused SDK wheels out of wheel/ before building."
        )
    return wheels[0]


def get_sdk_names(wheel):
    """Wheel distribution names may differ from Python import names."""
    sdk = _inspect_sdk_wheel(wheel)
    if sdk is None:
        raise ValueError(f"Unsupported SDK wheel: {wheel.name}")
    return sdk


def get_sdk_packages(wheel):
    """Return the SDK packages that must be collected explicitly.

    Only pyvitaisdk and vitai_marker need explicit collection. The other
    sibling packages are reached by normal PyInstaller analysis, while
    vitai_marker loads libtracking.so via ctypes at a path relative to
    __file__ and would otherwise be missing from the frozen app.
    """
    with zipfile.ZipFile(wheel) as archive:
        names = archive.namelist()

    packages = {
        name.split("/", 1)[0]
        for name in names
        if "/" in name
    }
    return [
        package
        for package in sorted(SDK_PACKAGE_ALLOWLIST)
        if package in packages
        and importlib.util.find_spec(package) is not None
    ]


def write_build_info(wheel_path):
    """
    将应用版本、Git 分支、commit id 和实际使用的 SDK wheel 信息
    写入 app/build_info.py。

    main_window.py 运行时只读取该模块，
    不需要执行 Git 命令，也不需要重新扫描 wheel。

    返回 (版本号, commit id 后 6 位)，供构建产物命名使用。
    """
    git_branch = get_git_branch()
    app_version = get_app_version(git_branch)
    commit_id = get_git_commit_id()

    # 例如：
    # pyvitaisdk4bc-1.0.13-py3-none-win_amd64.whl
    #
    # 转换为：
    # pyvitaisdk4bc-1.0.13-py3-none-win_amd64
    sdk_wheel = wheel_path.stem
    _, sdk_module = get_sdk_names(wheel_path)

    content = f'''"""Auto-generated build information.

This file is generated by build.py.
Do not edit the build constants manually.
"""

APP_VERSION = {app_version!r}
GIT_BRANCH = {git_branch!r}
GIT_COMMIT = {commit_id!r}
SDK_WHEEL = {sdk_wheel!r}
SDK_MODULE = {sdk_module!r}


def get_version_text() -> str:
    """Return application version suitable for UI display."""
    return f"Version: {{APP_VERSION}}"


def get_build_info() -> str:
    """Return full build information suitable for debug display."""
    return (
        f"Version: {{APP_VERSION}}"
        f" | Git: {{GIT_BRANCH}}"
        f" | SDK: {{SDK_WHEEL}}"
    )


def get_window_title(
    base_title: str = "视触觉传感器查看器",
) -> str:
    """Return the application window title with version information."""
    return f"{{base_title}} | Version: {{APP_VERSION}}"
'''

    BUILD_INFO_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    BUILD_INFO_FILE.write_text(
        content,
        encoding="utf-8",
    )

    print("[Build Info]")
    print(f"      Version    : {app_version}")
    print(f"      Git branch : {git_branch}")
    print(f"      Git commit : {commit_id}")
    print(f"      SDK wheel  : {sdk_wheel}")
    print(f"      Output     : {BUILD_INFO_FILE}")

    return app_version, commit_id


def install_sdk(wheel):
    """Stop the build if installation of the selected SDK fails."""
    print(f"[1/4] Installing SDK from: {wheel.name}")
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", str(wheel),
    ])


def install_deps():
    """Install cross-platform Python dependencies."""
    print("[2/4] Installing dependencies...")

    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "PyQt6", "pyqtgraph", "opencv-python", "numpy", "pyinstaller",
    ], cwd=PROJECT_ROOT)


def get_app_data_files():
    """UI assets that must ship with the executable.

    Do NOT add app/capture_client/data/ here: it contains runtime recordings
    (several GB of .npy/.mp4) and would blow past PyInstaller's 4 GB archive
    limit. app/capture_client/config/sensor_fingers.json is only bundled as a
    read-only default template; runtime config/data are written outside the
    PyInstaller temp dir (see app.capture_engine).
    """
    assets = [
        "app/styles.qss",
        "app/icons/combo_down_arrow.png",
        "app/capture_client/config/sensor_fingers.json",
    ]
    assets.extend(
        f"app/images/{path.name}"
        for path in sorted((PROJECT_ROOT / "app" / "images").iterdir())
        if path.is_file()
        and path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )
    # WTUVL mask 叠加依赖 app/onnx 下的模型；运行时代码从
    # _MEIPASS/app/onnx 读取，必须显式打包，否则功能静默回退原图。
    assets.extend(
        f"app/onnx/{path.name}"
        for path in sorted((PROJECT_ROOT / "app" / "onnx").iterdir())
        if path.is_file()
        and path.suffix.lower() == ".onnx"
    )
    return [asset for asset in assets if (PROJECT_ROOT / asset).is_file()]


def build_exe(wheel, app_version, commit_id):
    """Build the single-file executable with PyInstaller."""
    sdk_distribution, sdk_module = get_sdk_names(wheel)
    excluded_sdk = "pyvitaisdk" if sdk_module == "bcvts_gel" else "bcvts_gel"
    sep = ";" if sys.platform == "win32" else ":"
    name = f"ViTaiStudio-{app_version}-{commit_id}"

    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--clean", "--onedir", "--windowed", "--name", name,
    ]
    # Add each asset at its original app/... path so that the runtime
    # lookups (Path(__file__).parent/...) still resolve after packaging.
    for asset in get_app_data_files():
        src = PROJECT_ROOT / asset
        dst = str(Path(asset).parent.as_posix())
        cmd += ["--add-data", f"{src}{sep}{dst}"]

    sdk_packages = get_sdk_packages(wheel)
    if sdk_module not in sdk_packages:
        sdk_packages.append(sdk_module)
    for package in sdk_packages:
        cmd += ["--collect-all", package]

    if sys.platform == "win32":
        # duvc-ctl：C++ 扩展 + delvewheel 附带的 DLL，必须整体收集；
        # Linux 用 V4L2 读取相机参数，没有该依赖。
        cmd += ["--collect-all", "duvc_ctl"]

    cmd += [
        "--copy-metadata", sdk_distribution,
        "--exclude-module", excluded_sdk,
        "--collect-submodules", "scipy",
        "--collect-submodules", "skimage",
        "--collect-submodules", "cryptography",
        "--collect-submodules", "appdirs",
        "--collect-all", "comtypes",
        "--hidden-import", "PyQt6",
        "--hidden-import", "pyqtgraph",
        "--hidden-import", "cv2",
        "--hidden-import", "colorlog",
        "--hidden-import", "coloredlogs",
        "--hidden-import", "onnxruntime",
        "--hidden-import", "matplotlib",
        "--hidden-import", "appdirs",
        "main.py",
    ]

    print(f"[3/4] Building {name}...")
    print(
        f"      Platform: "
        f"{platform.system()} {platform.machine()}"
    )
    print(
        f"      Python: {platform.python_version()}"
    )

    subprocess.check_call(cmd, cwd=PROJECT_ROOT)


def main():
    print("=" * 50)
    print("  ViTai Sensor Viewer - Build Script")
    print(
        f"  Platform: "
        f"{platform.system()} {platform.machine()}"
    )
    print("=" * 50)
    print()

    # ---------------------------------------------------------
    # 1. 确定本次真正使用的 SDK wheel
    # ---------------------------------------------------------
    wheel = get_wheel_path()

    # ---------------------------------------------------------
    # 2. 在任何正式构建动作之前生成构建信息
    #
    # 如果当前分支为：
    #
    # dev-1.0.1
    #
    # app/build_info.py 中将写入：
    #
    # APP_VERSION = "1.0.1"
    # GIT_BRANCH = "dev-1.0.1"
    # GIT_COMMIT = "a1b2c3"
    # SDK_WHEEL = "pyvitaisdk4bc-1.0.13-py3-none-win_amd64"
    # ---------------------------------------------------------
    app_version, commit_id = write_build_info(wheel)

    print()

    # ---------------------------------------------------------
    # 3. 安装与 build_info.py 中完全相同的 wheel
    # ---------------------------------------------------------
    install_sdk(wheel)

    print()

    install_deps()

    print()

    build_exe(wheel, app_version, commit_id)

    dist = PROJECT_ROOT / "dist"

    print()
    print("[4/4] Build complete!")

    exe_name = (
        f"ViTaiStudio-{app_version}-{commit_id}.exe"
        if sys.platform == "win32"
        else f"ViTaiStudio-{app_version}-{commit_id}"
    )
    output_dir = dist / f"ViTaiStudio-{app_version}-{commit_id}"

    print(f"      Output: {output_dir / exe_name}")
    print(f"      Distribute the whole directory: {output_dir}")


if __name__ == "__main__":
    main()