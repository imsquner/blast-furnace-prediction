"""Fail-closed audit of the accepted Windows CPU environment; no training/install.

Call preflight before importing this version's model sources. This file is
standalone: it reads fixed environment evidence, never any earlier project code.
"""
import os

# These are the accepted process starting caps, not a claim about model settings.
PROCESS_CAPS = {
    'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2',
    'OPENBLAS_NUM_THREADS': '2', 'CUDA_VISIBLE_DEVICES': '',
}
for _key, _value in PROCESS_CAPS.items():
    os.environ[_key] = _value

import argparse
from collections import Counter
import contextlib
import datetime
import hashlib
import importlib
import importlib.metadata as metadata
import io
import json
from pathlib import Path
import platform
import struct
import subprocess
import sys
import time


WORKSPACE = next(p for p in Path(__file__).resolve().parents if (p / 'environment/accepted_snapshot/BASELINE_MANIFEST.json').is_file())
BASELINE = WORKSPACE / 'environment/accepted_snapshot'
PROJECT_PYTHON = Path(json.loads((BASELINE / 'BASELINE_MANIFEST.json').read_text(encoding='utf-8'))['platform']['project_interpreter'])
PINNED_BASELINE_MATERIALS = {
    'BASELINE_MANIFEST.json': '49b96d0f43c724b482848e5e3b6fa682ff05158d29007eb4d1c1183bf5af1189',
    'LOCK_FREEZE_PROJECT.txt': '433fc391b08a4e002f378150ef834ebc0b340789e7a104686ff1fcb962a34f3b',
    'CORE_WHEEL_PROVENANCE.json': 'c0526275ea14152c9d1c3d81ee9f2d7344228ec7ddbc3f0b3c4d6c621a84cd49',
    'PACKAGE_IMPLEMENTATION_FINGERPRINTS.json': 'cf90bc0d8c048ec1c13f7c11568f56eff19481f99014bf60ab926655077d73f6',
    'FROZEN_NUMERIC_BACKENDS.json': '4844c84805cf15488605955fe56ab7ca630ac4fb2cf5a9560584646496619028',
    'CACHE_WHEEL_BACKUP_RECEIPT.json': '648c1f0e197d665ce3ba92aa2d565b8ee6bd85b242b9a5494cacd9c8afc234bd',
}
NUMERIC_FLAGS = (
    'MKL_CBWR', 'ATEN_CPU_CAPABILITY', 'MKL_ENABLE_INSTRUCTIONS',
    'MKL_DEBUG_CPU_TYPE', 'MKL_DYNAMIC', 'MKL_THREADING_LAYER',
    'OPENBLAS_CORETYPE', 'OPENBLAS_VERBOSE', 'NPY_DISABLE_CPU_FEATURES',
    'NPY_ENABLE_CPU_FEATURES', 'DNNL_MAX_CPU_ISA', 'ONEDNN_MAX_CPU_ISA',
    'ONEDNN_DEFAULT_FPMATH_MODE', 'DNNL_DEFAULT_FPMATH_MODE',
    'OMP_DYNAMIC', 'OMP_PROC_BIND', 'OMP_PLACES', 'KMP_AFFINITY',
    'KMP_DETERMINISTIC_REDUCTION',
    'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', 'CUBLAS_WORKSPACE_CONFIG',
)
_PREEXISTING_NUMERIC_IMPORTS = [name for name in ('numpy', 'scipy', 'torch') if name in sys.modules]
# Current-version frozen startup conditions observed on the accepted local host.
# They are checked, never injected or removed, and are not a unique causal claim.
FROZEN_RUNTIME_LOADING_FLAGS = {'KMP_DUPLICATE_LIB_OK': 'TRUE', 'MKL_SERIAL': 'YES'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path, expected_sha256, expected_bytes=None):
    path = Path(path)
    if not path.is_file():
        raise RuntimeError('Frozen file missing: ' + str(path))
    if expected_bytes is not None and path.stat().st_size != expected_bytes:
        raise RuntimeError('Frozen file size drift: ' + str(path))
    actual = sha256(path)
    if actual != expected_sha256:
        raise RuntimeError('SHA256 drift: ' + str(path))
    return actual


def check_interpreter(actual, expected, version):
    if (os.path.normcase(str(Path(actual).resolve())) !=
            os.path.normcase(str(Path(expected).resolve())) or tuple(version) != (3, 12, 4)):
        raise RuntimeError('Fixed project interpreter and Python 3.12.4 required')


def check_freeze(actual, expected):
    def lines(value):
        return Counter(line.strip() for line in value.splitlines() if line.strip())
    observed, frozen = lines(actual), lines(expected)
    if observed != frozen:
        raise RuntimeError('Complete project freeze drift: ' + json.dumps({
            'extra': list((observed - frozen).elements()),
            'missing': list((frozen - observed).elements()),
        }, sort_keys=True))
    return sum(observed.values())


def check_numeric_flags(frozen, current):
    # Absence from the accepted record means unset, never permission to inject it.
    for name in set(NUMERIC_FLAGS) | set(frozen):
        if (current.get(name) or '') != (frozen.get(name) or ''):
            raise RuntimeError('Numeric backend flag drift: ' + name)


def check_runtime_loading_flags(current):
    for name, expected in FROZEN_RUNTIME_LOADING_FLAGS.items():
        if current.get(name) != expected:
            raise RuntimeError('Frozen runtime loading flag drift: ' + name)


def check_threadpools(pools):
    if not pools:
        raise RuntimeError('Loaded threadpool inventory is unexpectedly empty')
    for pool in pools:
        count = pool.get('num_threads')
        if type(count) is not int or not 0 < count <= 2:
            raise RuntimeError('Loaded threadpool violates starting cap: ' + json.dumps(pool, sort_keys=True))


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def _cpu_name():
    import winreg
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                        r'HARDWARE\DESCRIPTION\System\CentralProcessor\0',
                        0, winreg.KEY_READ) as key:
        return winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()


def _display_config(module):
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        module.show_config()
    return output.getvalue()


def _pip(*args):
    result = subprocess.run([str(PROJECT_PYTHON), '-m', 'pip', *args],
                            capture_output=True, text=True, check=True, timeout=120)
    return result.stdout


def preflight(output=None):
    """Return a fresh complete audit or raise; optionally save the successful audit.

    No repair, fallback, package installation, or old-project execution is allowed.
    The recorded threadpools are this preflight process's loaded backend pools.
    """
    started = time.monotonic()
    if _PREEXISTING_NUMERIC_IMPORTS:
        raise RuntimeError('Environment guard must be imported before numeric libraries: ' +
                           ', '.join(_PREEXISTING_NUMERIC_IMPORTS))
    for name, value in PROCESS_CAPS.items():
        if os.environ.get(name) != value:
            raise RuntimeError('Process starting cap changed after guard import: ' + name)
    runtime_loading_flags = {name: os.environ.get(name) for name in FROZEN_RUNTIME_LOADING_FLAGS}
    check_runtime_loading_flags(runtime_loading_flags)
    check_interpreter(sys.executable, PROJECT_PYTHON, sys.version_info[:3])
    if platform.system() != 'Windows' or struct.calcsize('P') != 8:
        raise RuntimeError('Accepted Windows x64 CPU environment required')
    windows = sys.getwindowsversion()
    os_version = '.'.join(str(part) for part in (windows.major, windows.minor, windows.build))
    if os_version != '10.0.22631' or platform.machine() != 'AMD64':
        raise RuntimeError('Accepted Windows build/architecture drift')

    material_hashes = {name: check_file(BASELINE / name, expected)
                       for name, expected in PINNED_BASELINE_MATERIALS.items()}
    record = read_json(BASELINE / 'BASELINE_MANIFEST.json')
    if record['baseline_id'] != 'AIC_LOCAL_WIN_PY3124_CPU' or not record['ready_for_formal_training']:
        raise RuntimeError('Accepted local baseline is not ready')
    cpu_name = _cpu_name()
    if record['platform']['cpu'] not in cpu_name:
        raise RuntimeError('Accepted local CPU drift: ' + cpu_name)
    expected_base = Path(record['platform']['observed_base_interpreter']).parent.resolve()
    if Path(sys.base_prefix).resolve() != expected_base:
        raise RuntimeError('Host Python base prefix drift')
    venv_configuration = (PROJECT_PYTHON.parent.parent / 'pyvenv.cfg').read_text(encoding='utf-8')
    configuration = {key.strip(): value.strip()
                     for key, value in (line.split('=', 1) for line in venv_configuration.splitlines() if '=' in line)}
    if configuration.get('include-system-site-packages', '').strip().lower() != 'true':
        raise RuntimeError('Project venv must reuse accepted host system-site-packages')

    frozen_backend = read_json(BASELINE / 'FROZEN_NUMERIC_BACKENDS.json')
    flags = {name: os.environ.get(name) for name in NUMERIC_FLAGS}
    frozen_flags = frozen_backend.get('numeric_backend_flags', frozen_backend.get('environment_flags', {}))
    check_numeric_flags(frozen_flags, flags)
    package_versions = {name: metadata.version(name) for name in record['installed_aic_packages']}
    if package_versions != record['installed_aic_packages']:
        raise RuntimeError('Direct AIC dependency version drift: ' + json.dumps(package_versions, sort_keys=True))
    freeze = _pip('freeze', '--all')
    freeze_path = BASELINE / record['frozen_project_dependencies']['relative_to_baseline']
    check_file(freeze_path, record['frozen_project_dependencies']['sha256'])
    freeze_count = check_freeze(freeze, freeze_path.read_text(encoding='utf-8-sig'))
    if freeze_count != 103:
        raise RuntimeError('Expected complete 103-entry dependency freeze')
    pip_check = _pip('check').strip()

    core_checks = 0
    for wheel in read_json(BASELINE / 'CORE_WHEEL_PROVENANCE.json'):
        for item in wheel['host_binary_checks']:
            check_file(expected_base / 'Lib/site-packages' / item['entry'], item['sha256'])
            core_checks += 1
    if core_checks != 142:
        raise RuntimeError('Incomplete shared core fingerprint inventory')
    installed = record['installed_binary_fingerprints']
    if len(installed) != 3128:
        raise RuntimeError('Incomplete installed fingerprint inventory')
    for item in installed:
        check_file(item['path'], item['sha256'], item['bytes'])
    # The separately pinned implementation record must agree with the manifest.
    implementation = read_json(BASELINE / 'PACKAGE_IMPLEMENTATION_FINGERPRINTS.json')
    known = {item['path']: (item['bytes'], item['sha256']) for item in installed}
    implementation_count = 0
    for name, package in implementation['packages'].items():
        if metadata.version(name) != package['version']:
            raise RuntimeError('Implementation package version drift: ' + name)
        for item in package['files']:
            if known.get(item['path']) != (item['bytes'], item['sha256']):
                raise RuntimeError('Implementation fingerprint missing from accepted manifest: ' + item['path'])
            implementation_count += 1
    evidence_hashes = {item['file']: check_file(BASELINE / item['file'], item['sha256'], item['bytes'])
                       for item in record['evidence_files']}

    # All setup and drift rejection above precede the first numeric import.
    np = importlib.import_module('numpy')
    scipy = importlib.import_module('scipy')
    torch = importlib.import_module('torch')
    importlib.import_module('scipy.linalg')  # Load its BLAS pool for the inventory.
    imports = {module.__name__: {'version': module.__version__,
                                'path': str(Path(module.__file__).resolve())}
               for module in (np, scipy, torch)}
    if imports != record['actual_core_imports']:
        raise RuntimeError('Actual core import paths/versions drift: ' + json.dumps(imports, sort_keys=True))
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError('Accepted CPU-only Torch build required')
    configurations = {'numpy': _display_config(np), 'scipy': _display_config(scipy),
                      'torch': torch.__config__.show()}
    if configurations != frozen_backend['configurations']:
        raise RuntimeError('Frozen numeric backend build configuration drift')
    threadpool_info = importlib.import_module('threadpoolctl').threadpool_info
    pools = threadpool_info()
    check_threadpools(pools)

    result = {
        'schema_version': 1, 'status': 'PASS_ACCEPTED_LOCAL_ENVIRONMENT',
        'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'baseline_id': record['baseline_id'], 'python_executable': str(Path(sys.executable).resolve()),
        'python_version': platform.python_version(), 'python_full_version': sys.version,
        'base_prefix': sys.base_prefix, 'system': platform.system(), 'os_version': os_version,
        'platform': platform.platform(), 'architecture': platform.machine(),
        'cpu_name_read_only_registry': cpu_name, 'logical_cpu_count': os.cpu_count(),
        'compute_mode': 'CPU', 'process_starting_caps': dict(PROCESS_CAPS),
        'numeric_backend_flags': flags,
        'inherited_runtime_loading_flags': runtime_loading_flags,
        'frozen_runtime_loading_flags': dict(FROZEN_RUNTIME_LOADING_FLAGS),
        'runtime_loading_flags_scope': 'Fixed current-version startup conditions, verified without modification. They do not establish the unique cause of cross-hardware numerical differences.',
        'core_imports': imports,
        'direct_aic_package_versions': package_versions, 'complete_freeze_entries_checked': freeze_count,
        'complete_freeze_unchanged': True, 'pip_check': pip_check,
        'shared_core_files_checked': core_checks, 'installed_binary_fingerprints_checked': len(installed),
        'implementation_fingerprints_checked': implementation_count,
        'fixed_baseline_material_hashes': material_hashes, 'baseline_evidence_file_hashes': evidence_hashes,
        'numeric_backend_configurations': configurations, 'loaded_threadpools': pools,
        'torch_num_threads_in_preflight': torch.get_num_threads(),
        'torch_num_interop_threads_in_preflight': torch.get_num_interop_threads(),
        'torch_cpu_capability': torch.backends.cpu.get_cpu_capability(),
        'torch_deterministic_algorithms_in_preflight': torch.are_deterministic_algorithms_enabled(),
        'thread_scope': 'Preflight loaded pools have 0 < num_threads <= 2. Model source retains FT/Time CatBoost internal 4 and RealMLP 2; this audit does not assert every training framework uses 2 threads.',
        'training_started_by_this_check': False, 'dependencies_installed_or_upgraded': False,
        'cross_machine_reproduction_verified': False, 'elapsed_seconds': time.monotonic() - started,
    }
    if output is not None:
        destination = Path(output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    result = preflight(arguments.output)
    print(json.dumps({key: result[key] for key in ('status', 'baseline_id', 'complete_freeze_entries_checked',
                      'shared_core_files_checked', 'installed_binary_fingerprints_checked', 'elapsed_seconds')},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
