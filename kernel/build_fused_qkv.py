"""构建 kernel/fused_qkv.py 里的融合 CUDA kernel 扩展。

为什么需要这个脚本
------------------
首次构建要 nvcc + MSVC(cl.exe) + ninja，而 torch 的 load_inline 不会自己去调
vcvars64.bat。环境不全时它会抛异常，被 fused_qkv 捕获后**静默回退到普通实现** ——
人很难发现"融合 kernel 其实没生效"。这里把整套准备一次做完，并把结果记下来。

用法
----
    python kernel/build_fused_qkv.py             # 构建（已存在则跳过；--force 强制重编）
    python kernel/build_fused_qkv.py --check     # 只报告状态（不导入 torch，很快）
    python kernel/build_fused_qkv.py --check --json

产物
----
    .cache/torch_ext/vts_fused_qkv/vts_fused_qkv.pyd
    .cache/torch_ext/vts_fused_qkv/BUILD_INFO.json   ← arch / torch / cuda / 时间

注意：.pyd 是按**构建机那张卡**的架构编的（默认只有一种，比如 sm_120）。
     到别的架构上要重编，或者构建前设 TORCH_CUDA_ARCH_LIST="8.0;8.9;12.0" 编多架构。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
EXT_DIR = ROOT / ".cache" / "torch_ext" / "vts_fused_qkv"
PYD = EXT_DIR / "vts_fused_qkv.pyd"
BUILD_INFO = EXT_DIR / "BUILD_INFO.json"

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


# ---------------------------------------------------------------- 环境探测

def device_info() -> tuple[str, str] | None:
    """(compute_cap, 卡名)，例如 ("12.0", "NVIDIA GeForce RTX 5070 Laptop GPU")。"""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=compute_cap,name", "--format=csv,noheader"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=8,
            creationflags=_NO_WINDOW,
        )
        line = (out.stdout or "").strip().splitlines()[0]
        cap, name = [x.strip() for x in line.split(",", 1)]
        return cap, name
    except Exception:
        return None


def _pick_vcvars() -> list[Path]:
    """列出候选 vcvars64.bat，按"最可能能用"排序。

    机器上常同时装着多个 VS；vswhere -latest 可能挑到很新的那个，而新 cl 未必被当前
    nvcc 接受（CUDA 对 MSVC 版本有上限）。所以：
        显式指定 VTS_MSVC_VCVARS  >  路径里带 2022 的  >  其它（含 vswhere 的结果）
    第一个跑不通时，可以手动指环境变量换一个。
    """
    cands: list[Path] = []
    explicit = os.environ.get("VTS_MSVC_VCVARS")
    if explicit:
        cands.append(Path(explicit))
    for base in (r"C:\Program Files\Microsoft Visual Studio",
                 r"C:\Program Files (x86)\Microsoft Visual Studio"):
        cands += list(Path(base).glob("*/*/VC/Auxiliary/Build/vcvars64.bat"))
    vswhere = (Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
               / "Microsoft Visual Studio" / "Installer" / "vswhere.exe")
    if vswhere.is_file():
        try:
            out = subprocess.run(
                [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20,
                creationflags=_NO_WINDOW,
            )
            for line in (out.stdout or "").splitlines():
                cands.append(Path(line.strip()) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat")
        except Exception:
            pass

    uniq: list[Path] = []
    for c in cands:
        if c.is_file() and c not in uniq:
            uniq.append(c)
    uniq.sort(key=lambda p: (0 if "\\2022\\" in str(p) else 1, str(p)))
    return uniq


def _apply_msvc_env(vcvars: Path) -> None:
    """跑一次 vcvars64.bat 并把它的环境变量搬进当前进程。

    vcvars 只对当次 cmd 会话生效，所以用「vcvars && set」把环境 dump 出来再解析。
    直接写 `cmd /c "路径 && set"` 会被嵌套引号坑到，这里落地成临时 .bat 更稳。
    """
    import tempfile

    bat = Path(tempfile.gettempdir()) / "vts_vcvars_env.bat"
    bat.write_text(f'@call "{vcvars}" >nul\r\n@set\r\n', encoding="mbcs")
    try:
        out = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True,
                             encoding="mbcs", errors="replace", creationflags=_NO_WINDOW)
    finally:
        try:
            bat.unlink()
        except OSError:
            pass
    if out.returncode != 0:
        raise RuntimeError(f"vcvars64.bat 执行失败：{(out.stderr or out.stdout or '')[:300]}")
    for line in (out.stdout or "").splitlines():
        key, sep, val = line.partition("=")
        if sep and key and not key.startswith("="):
            os.environ[key] = val
    if shutil.which("cl") is None:
        raise RuntimeError(f"跑完 {vcvars.name} 仍然找不到 cl.exe")


def _ensure_ninja() -> str | None:
    found = shutil.which("ninja")
    if found:
        return found
    for base in (r"C:\Program Files (x86)\Microsoft Visual Studio",
                 r"C:\Program Files\Microsoft Visual Studio"):
        for p in Path(base).glob("*/*/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja"):
            exe = p / "ninja.exe"
            if exe.is_file():
                os.environ["PATH"] = str(p) + os.pathsep + os.environ["PATH"]
                return str(exe)
    return None


def _cuobjdump() -> str | None:
    tool = shutil.which("cuobjdump")
    if tool:
        return tool
    cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if cuda:
        p = Path(cuda) / "bin" / "cuobjdump.exe"
        if p.is_file():
            return str(p)
    for p in Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob(r"v*\bin\cuobjdump.exe"):
        return str(p)
    return None


def pyd_archs() -> list[str]:
    """从 .pyd 里读出编了哪些 sm_XX。"""
    tool = _cuobjdump()
    if not tool or not PYD.is_file():
        return []
    try:
        out = subprocess.run([tool, "-lelf", str(PYD)], capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=30,
                             creationflags=_NO_WINDOW)
        return sorted({f"sm_{m}" for m in re.findall(r"\.sm_(\d+)\.cubin", out.stdout or "")})
    except Exception:
        return []


# ---------------------------------------------------------------- 状态

def status(as_json: bool = False) -> int:
    """不导入 torch：只看构建产物 + 当前设备架构。返回 0=可用，1=不可用/需重建。"""
    info = {}
    if BUILD_INFO.is_file():
        try:
            info = json.loads(BUILD_INFO.read_text(encoding="utf-8"))
        except Exception:
            info = {}
    archs = pyd_archs() or [f"sm_{a}" for a in info.get("archs", [])]
    dev = device_info()
    cap = dev[0] if dev else ""
    want = "sm_" + cap.replace(".", "") if cap else ""

    if not PYD.is_file():
        st, detail = "missing", "未构建：融合 kernel 不可用，会回退普通实现"
    elif want and archs and want not in archs:
        st, detail = "mismatch", f".pyd 编的是 {'/'.join(archs)}，当前设备是 {want}（{dev[1]}），需要重建"
    else:
        bits = [f"{'/'.join(archs) or '未知架构'}"]
        if info.get("torch"):
            bits.append(f"torch {info['torch']}")
        if info.get("built_at"):
            bits.append(info["built_at"])
        st, detail = "ok", " · ".join(bits)

    if as_json:
        print(json.dumps({"status": st, "detail": detail, "archs": archs, "device": dev,
                          "pyd": str(PYD), "build_info": info}, ensure_ascii=False))
    else:
        tag = {"ok": "可用", "missing": "未构建", "mismatch": "架构不匹配"}[st]
        print(f"[{tag}] {detail}")
    return 0 if st == "ok" else 1


# ---------------------------------------------------------------- 构建

def build(force: bool = False) -> int:
    if not force:
        rc = status()
        if rc == 0:
            print("已构建，跳过（--force 强制重编）")
            return 0

    dev = device_info()
    print(f"设备：{dev[1] if dev else '未知'}（compute_cap {dev[0] if dev else '?'}）")

    if os.name == "nt":
        cands = _pick_vcvars()
        if not cands:
            print("找不到 vcvars64.bat：需要 Visual Studio 的 C++ 生成工具。", file=sys.stderr)
            return 2
        vcvars = cands[0]
        print(f"MSVC：{vcvars}")
        try:
            _apply_msvc_env(vcvars)
        except Exception as exc:
            print(f"{exc}", file=sys.stderr)
            if len(cands) > 1:
                print("其它候选：", file=sys.stderr)
                for c in cands[1:]:
                    print(f"  VTS_MSVC_VCVARS={c}", file=sys.stderr)
            return 2
    ninja = _ensure_ninja()
    if ninja is None:
        print("找不到 ninja：pip install ninja 或装 VS 的 CMake 组件。", file=sys.stderr)
        return 2
    if shutil.which("nvcc") is None:
        cuda = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
        if cuda and (Path(cuda) / "bin" / "nvcc.exe").is_file():
            os.environ["PATH"] = str(Path(cuda) / "bin") + os.pathsep + os.environ["PATH"]
        else:
            print("找不到 nvcc：装 CUDA Toolkit 或设 CUDA_PATH。", file=sys.stderr)
            return 2

    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".cache" / "torch_ext"))
    if force and EXT_DIR.is_dir():
        shutil.rmtree(EXT_DIR, ignore_errors=True)
        print(f"已删除旧构建：{EXT_DIR}")

    sys.path.insert(0, str(TOOLS))
    t0 = time.perf_counter()
    try:
        import torch

        import fused_qkv

        tmp = fused_qkv._prepare_temp()
        print(f"临时目录：{tmp or '(找不到无空格可写目录)'}")
        if " " in tmp:
            print("警告：nvcc 的临时目录带空格时会**静默失败**（只返回 1，不报错）。", file=sys.stderr)
            print("      解决办法（任选其一）：", file=sys.stderr)
            print('        set VTS_BUILD_TMP=D:\\some\\dir          (路径不要含空格)', file=sys.stderr)
            print(f'        mklink /J D:\\vts_tmp "{ROOT / ".cache" / "tmp"}"   (建个无空格 junction)', file=sys.stderr)
        print(f"构建中（torch {torch.__version__} / CUDA {torch.version.cuda}）…", flush=True)
        fused_qkv.load()
    except Exception as exc:
        print(f"构建失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        print("提示：通常是缺 MSVC/ninja，或 nvcc 版本与 torch 不匹配。", file=sys.stderr)
        return 2
    build_s = time.perf_counter() - t0

    # 冒烟（同时验证 arch 是否真的能跑）
    try:
        fused_qkv._smoke_test()
        smoke = "ok"
    except Exception as exc:
        smoke = f"{type(exc).__name__}: {exc}"
        print(f"冒烟失败：{smoke}", file=sys.stderr)

    archs = pyd_archs()
    info = {
        "archs": [a.replace("sm_", "") for a in archs],
        "device": dev[1] if dev else "",
        "device_cap": dev[0] if dev else "",
        "torch": torch.__version__,
        "cuda": str(torch.version.cuda),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "build_seconds": round(build_s, 1),
        "smoke": smoke,
        "pyd_bytes": PYD.stat().st_size if PYD.is_file() else 0,
    }
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    BUILD_INFO.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"完成：{PYD}（{info['pyd_bytes'] / 1024:.0f} KB，{build_s:.1f}s）")
    print(f"架构：{'/'.join(archs) or '未知'}   冒烟：{smoke}")
    return 0 if smoke == "ok" else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="构建/检查融合 CUDA kernel 扩展")
    ap.add_argument("--check", action="store_true", help="只报告状态，不构建")
    ap.add_argument("--json", action="store_true", help="配合 --check 输出 JSON")
    ap.add_argument("--force", action="store_true", help="删掉旧构建强制重编")
    args = ap.parse_args()
    if args.check:
        return status(args.json)
    return build(args.force)


if __name__ == "__main__":
    raise SystemExit(main())
