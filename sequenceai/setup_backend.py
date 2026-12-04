"""Install and check the Julia backend from Python; no Julia source editing needed."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import shlex
import subprocess
import sys
import tomllib

SURROGATE_MODELS_URL = 'https://github.com/JoseRodriguezRomero/SurrogateModels.git'


def run(command, **kwargs):
    print(shlex.join(map(os.fspath, command)), flush=True)
    return subprocess.run(command, check=True, **kwargs)


def update_sources(project: Path):
    target = project / 'external' / 'SurrogateModels'
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        run(['git', 'clone', SURROGATE_MODELS_URL, str(target)])
        return
    changes = subprocess.check_output(['git', '-C', str(target), 'status', '--porcelain'], text=True)
    if changes.strip():
        raise RuntimeError('SurrogateModels has local changes; preserve them before updating')
    origin = subprocess.check_output(['git', '-C', str(target), 'remote', 'get-url', 'origin'], text=True).strip()
    if origin != SURROGATE_MODELS_URL:
        raise RuntimeError(f'Unexpected SurrogateModels origin: {origin}')
    run(['git', '-C', str(target), 'fetch', 'origin', 'HEAD'])
    run(['git', '-C', str(target), 'checkout', '--detach', 'FETCH_HEAD'])


def install(project: Path, julia: str, env: dict):
    config = tomllib.loads((project / 'Project.toml').read_text())
    packages = []
    for source in config['sources'].values():
        url = source['url']
        refs = subprocess.check_output(['git', 'ls-remote', '--symref', url, 'HEAD'], text=True)
        match = re.search(r'ref: refs/heads/(\S+)\s+HEAD', refs)
        if not match:
            raise RuntimeError(f'Cannot determine default branch: {url}')
        packages.append(f'Pkg.PackageSpec(url={json.dumps(url)}, rev={json.dumps(match[1])})')
    update_sources(project)
    # Only backend package-manager calls are sent to Julia; experiment logic is Python.
    code = ('using Pkg; VERSION >= v"1.13" || error("Julia 1.13 or later required"); '
            f'Pkg.add([{", ".join(packages)}]); '
            'Pkg.update(["QuantumSavory", "GenerativeModelProtocols"]); '
            'Pkg.instantiate(); Pkg.precompile()')
    # Pkg.add/update/instantiate otherwise precompile automatically after each
    # operation. Resolve everything first, then run the single explicit pass above.
    install_env = dict(env, JULIA_PKG_PRECOMPILE_AUTO='0')
    run([julia, '--startup-file=no', f'--project={project}', '-e', code], env=install_env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('install', 'check', 'simulate'))
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1] / 'julia')
    parser.add_argument('--julia', default=os.environ.get('PYTHON_JULIACALL_EXE') or shutil.which('julia'))
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if not args.julia:
        parser.error('Install Julia 1.13 with Juliaup and put julia on PATH, or pass --julia')
    project = args.project.resolve()
    if not (project / 'Project.toml').is_file():
        parser.error(f'Project.toml not found in {project}')
    env = dict(os.environ, JULIA_PYTHONCALL_EXE=sys.executable)
    if args.command == 'install':
        install(project, args.julia, env)
    elif args.command == 'check':
        code = ('using TOML, UUIDs; '
                'for (name, uuid) in TOML.parsefile(joinpath(dirname(Base.active_project()), "Project.toml"))["deps"]; '
                'Base.require(Base.PkgId(UUID(uuid), name)); println("Loaded ", name); end')
        run([args.julia, '--startup-file=no', f'--project={project}', '-e', code], env=env)
    else:
        script = project / 'external' / 'SurrogateModels' / 'run_simulations' / 'RunSimulations.jl'
        if not script.is_file():
            parser.error('Run the install command first to fetch SurrogateModels')
        if args.threads < 1:
            parser.error('--threads must be positive')
        # The upstream experiment writes ../qsavory_data relative to its working directory.
        (project.parent / 'qsavory_data').mkdir(exist_ok=True)
        run([args.julia, '--startup-file=no', f'--project={project}',
             f'--threads={args.threads}', str(script)], cwd=project, env=env)


if __name__ == '__main__':
    main()
