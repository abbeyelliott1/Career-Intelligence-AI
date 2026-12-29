import ast
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

PACKAGE = ROOT / "src" / "career_intelligence"

SCAN_DIRECTORIES = [
    ROOT / "src",
    ROOT / "tests",
    ROOT / "scripts",
    ROOT / "experiments"
]


def discover_python_files():

    files = []

    for directory in SCAN_DIRECTORIES:

        if directory.exists():
            files.extend(directory.rglob("*.py"))

    app = ROOT / "app.py"

    if app.exists():
        files.append(app)

    return sorted(set(files))


def discover_local_modules():

    return {
        path.stem
        for path in PACKAGE.rglob("*.py")
        if path.name != "__init__.py"
    }


# --------------------------------------------------
# 1. VALIDATE PACKAGE STRUCTURE
# --------------------------------------------------

def validate_package():

    problems = []

    if not PACKAGE.exists():

        problems.append(
            f"Package directory does not exist: {PACKAGE}"
        )

        return problems

    directories = {PACKAGE}

    directories.update(
        path.parent
        for path in PACKAGE.rglob("*.py")
    )

    for directory in sorted(directories):

        if not (directory / "__init__.py").exists():

            problems.append(
                f"Missing __init__.py: "
                f"{directory.relative_to(ROOT)}"
            )

    return problems


# --------------------------------------------------
# 2. VALIDATE PYTHON SYNTAX
# --------------------------------------------------

def validate_syntax(files):

    problems = []

    for path in files:

        try:

            source = path.read_text(
                encoding="utf-8"
            )

            compile(
                source,
                str(path),
                "exec"
            )

        except SyntaxError as error:

            problems.append(
                f"{path.relative_to(ROOT)}:"
                f"{error.lineno} — {error.msg}"
            )

    return problems


# --------------------------------------------------
# 3. DETECT OUTDATED LOCAL IMPORTS
# --------------------------------------------------

def validate_imports(files, local_modules):

    problems = []

    for path in files:

        source = path.read_text(
            encoding="utf-8"
        )

        try:
            tree = ast.parse(source)
        except SyntaxError:
            continue

        for node in ast.walk(tree):

            imports = []

            if isinstance(node, ast.Import):

                imports = [
                    alias.name
                    for alias in node.names
                ]

            elif isinstance(node, ast.ImportFrom):

                if node.level == 0 and node.module:
                    imports = [node.module]

            for module in imports:

                root_module = module.split(".")[0]

                if root_module in local_modules:

                    problems.append(
                        f"{path.relative_to(ROOT)}:"
                        f"{node.lineno} — "
                        f"Potential outdated import: {module}"
                    )

    return problems


# --------------------------------------------------
# 4. DETECT FRAGILE FILE PATHS
# --------------------------------------------------

def validate_paths(files):

    warnings = []

    relative_path_pattern = re.compile(
        r"""Path\s*\(\s*["'](?:data|models)(?:/|["'])"""
    )

    for path in files:

        if path in [
            PACKAGE / "config.py",
            Path(__file__).resolve()
        ]:
            continue

        source = path.read_text(
            encoding="utf-8"
        )

        for line_number, line in enumerate(
            source.splitlines(),
            start=1
        ):

            local_root = (
                "__file__" in line
                and (
                    "parents[" in line
                    or ".parent" in line
                )
            )

            relative_path = (
                relative_path_pattern.search(line)
            )

            if local_root or relative_path:

                warnings.append(
                    f"{path.relative_to(ROOT)}:"
                    f"{line_number} — "
                    "Review project-relative path"
                )

    return warnings


# --------------------------------------------------
# 5. PRINT REPORT
# --------------------------------------------------

def print_section(heading, findings):

    print(f"\n--- {heading} ---")

    if findings:

        for finding in findings:
            print(f"- {finding}")

    else:
        print("No issues detected.")


def main():

    files = discover_python_files()

    local_modules = discover_local_modules()

    package_problems = validate_package()

    syntax_problems = validate_syntax(files)

    import_problems = validate_imports(
        files,
        local_modules
    )

    path_warnings = validate_paths(files)

    print("\n=== ARCHITECTURE VALIDATION ===")
    print(f"Python files scanned: {len(files)}")
    print(f"Local modules identified: {len(local_modules)}")

    print_section(
        "PACKAGE STRUCTURE",
        package_problems
    )

    print_section(
        "PYTHON SYNTAX",
        syntax_problems
    )

    print_section(
        "OUTDATED IMPORTS",
        import_problems
    )

    print_section(
        "FILE PATH WARNINGS",
        path_warnings
    )

    errors = (
        len(package_problems)
        + len(syntax_problems)
        + len(import_problems)
    )

    print("\n=== SUMMARY ===")
    print(f"Potential architectural errors: {errors}")
    print(f"Path warnings: {len(path_warnings)}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())