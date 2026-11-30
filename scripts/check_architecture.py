#!/usr/bin/env python3
"""Check EmberField layer boundaries without requiring a CUDA compiler."""
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
# Preserve strings while removing comments, so examples and Doxygen do not become code.
TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*.*?\*/', re.S)

def uncomment(text):
    return TOKENS.sub(lambda m: " " if m[0].startswith(("//", "/*")) else m[0], text)

def code_only(text):
    return re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', '""', uncomment(text))

def check():
    failures = []
    files = sorted(p for base in ("src", "include") for p in (ROOT / base).rglob("*") if p.suffix in (".cu", ".cuh"))
    for path in files:
        rel = path.relative_to(ROOT)
        parts = rel.parts
        layer = parts[1]
        source = path.read_text(encoding="utf-8")
        text = uncomment(source)
        for match in re.finditer(r'^\s*#include\s*[<"]([^>"\n]+)[>"]', text, re.M):
            name = match[1]
            resolved = path.parent / name
            if not resolved.is_file():
                resolved = ROOT / "include" / name
            if not resolved.is_file():
                if name.startswith(("Core/", "Backend/", "Frontend/")) or name.startswith("."):
                    failures.append(f"{rel}: missing project include {name}")
                continue
            target = resolved.resolve().relative_to(ROOT.resolve()).parts
            if target[0] not in ("include", "src"):
                continue
            destination = target[1]
            if layer == "Core" and destination != "Core":
                failures.append(f"{rel}: Core includes {destination}: {name}")
            if layer == "Backend" and destination == "Frontend":
                failures.append(f"{rel}: Backend includes Frontend: {name}")
            if layer == "Core" and destination == "Core":
                allowed = {"DataStructure": {"DataStructure"}, "Kernel": {"Kernel", "DataStructure"},
                           "Operators": {"Operators", "Kernel", "DataStructure"},
                           "Algorithms": {"Algorithms", "Operators", "DataStructure"}}
                if target[2] not in allowed.get(parts[2], set()):
                    failures.append(f"{rel}: forbidden Core include {name}")
        code = code_only(source)
        if re.search(r"\b__(?:global|device)__\b", code) and parts[1:3] != ("Core", "Kernel"):
            failures.append(f"{rel}: device implementation outside Core/Kernel")
        if "<<<" in code and parts[1:3] != ("Core", "Operators"):
            failures.append(f"{rel}: kernel launch outside Core/Operators")
        math = r"\b(?:cublas[SD](?:scal|axpy|dot|nrm2|gemv|gemm|geam)|cusparse(?:SpMV|SpMM|SpGEMM_compute|SpGEMM_copy|Csr2cscEx2))\s*\("
        if re.search(math, code) and parts[1:3] != ("Core", "Operators"):
            failures.append(f"{rel}: CUDA math call outside Core/Operators")
        libraries = r"(?:cublas|cusparse|cusolver|cufft|curand)"
        library = rf"\b{libraries}[A-Z]\w*\s*\("
        raw_resource = rf"\b{libraries}\w*(?:Handle|Descr|Descriptor)_t\b"
        if layer in ("Backend", "Frontend") and re.search(f"{library}|{raw_resource}", code):
            failures.append(f"{rel}: CUDA library call or raw resource outside Core")
        handle_lifetime = r"\b(?:cublas|cusparse)(?:Create|Destroy|SetMathMode|SetPointerMode|SetStream)\s*\("
        if re.search(handle_lifetime, code) and parts[1:4] != ("Core", "DataStructure", "Execution"):
            failures.append(f"{rel}: CUDA handle lifecycle outside Core/DataStructure/Execution")
        template_definition = r"(?:^|[{};])\s*(?:extern\s+)?template\s*(?:<|(?:class|struct)\s)"
        if path.suffix == ".cu" and re.search(template_definition, code, re.M):
            failures.append(f"{rel}: keep template definitions in .cuh headers")
        # Call-local RAII temporaries are allowed in Algorithms. Long-lived ownership
        # and cache lifetimes require semantic review, not container keyword bans.
    # Check actual build membership as well as include direction.
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    targets = {}
    for match in re.finditer(r"(?:add_library|add_executable|target_sources)\s*\(\s*(\w+)(.*?)\)", cmake, re.S):
        for source in re.findall(r"src/[A-Za-z0-9_/]+\.cu", match[2]):
            targets.setdefault(source, set()).add(match[1])
    for path in (ROOT / "src").rglob("*.cu"):
        rel = path.relative_to(ROOT).as_posix()
        layer = path.relative_to(ROOT / "src").parts[0]
        expected = {"Core": {"emberfield_core"}, "Backend": {"emberfield"},
                    "Frontend": {"emberfield_frontend", "emberfield_cli"}}[layer]
        if len(targets.get(rel, set())) != 1 or not targets[rel] <= expected:
            failures.append(f"{rel}: wrong build target {sorted(targets.get(rel, set()))}")
    return files, failures

if __name__ == "__main__":
    files, failures = check()
    for failure in failures:
        print(failure)
    print(f"Checked {len(files)} formal files; {len(failures)} boundary violations")
    sys.exit(bool(failures))
