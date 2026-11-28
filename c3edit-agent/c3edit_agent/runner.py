"""Load validated configuration and construct the editing pipeline."""

from pathlib import Path
import sys
import yaml
from .backends import DEFAULT_BACKEND, SUPPORTED_BACKENDS
from .pipeline import Pipeline


def load_pipeline(path):
    """Load YAML, resolve configured paths and validate the prompt set."""
    path = Path(path).resolve()
    text = path.read_text()
    config = yaml.safe_load(text)
    backend = config['editor'].get('backend', DEFAULT_BACKEND)
    if backend not in SUPPORTED_BACKENDS:
        raise ValueError(f'Unknown editor backend: {backend}')
    paths = [('sam', 'checkpoint')]
    if backend in ('flux_local', 'qwen_local'):
        paths.append(('editor', 'model_path'))
    else:
        for key in ('endpoint', 'model', 'api_key_env'):
            if not config['editor'].get(key):
                raise ValueError(f'Fill editor.{key} in configuration')
    for section, key in paths:
        value = config[section][key]
        if not value:
            raise ValueError(f'Fill {section}.{key} in configuration')
        candidate = Path(value).expanduser()
        config[section][key] = str(
            candidate if candidate.is_absolute() else path.parent / candidate
        )
    output = Path(config['output_dir']).expanduser()
    config['output_dir'] = str(output if output.is_absolute() else path.parent / output)
    if not config['api']['endpoint']:
        raise ValueError('Fill api.endpoint in configuration')
    if 'prompts_dir' in config:
        directory = Path(config['prompts_dir']).expanduser()
        if not directory.is_absolute():
            directory = path.parent / directory
    else:
        directory = Path(__file__).resolve().parents[1] / 'prompts'
        if not directory.is_dir():
            directory = Path(sys.prefix) / 'share/c3edit-agent/prompts'
    if not directory.is_dir():
        raise FileNotFoundError(f'Prompt directory not found: {directory}')
    prompts = {p.stem: p.read_text() for p in directory.glob('*.txt')}
    # Resolve custom prompt sets exported with the earlier filenames.
    for previous, current in {
        'anchor_v2': 'anchor_scope_review',
        'explicit_plan': 'instruction_enhancement_plan',
        'progressive_plan': 'multi_step_decomposition_plan',
    }.items():
        if current not in prompts and previous in prompts:
            prompts[current] = prompts.pop(previous)
    required = {
        'decompose',
        'preservation_questions',
        'instruction_enhancement_plan',
        'multi_step_decomposition_plan',
        'verify',
        'targeted',
        'compare',
        'preservation',
        'classify',
        'repair_location',
        'repair_edit',
        'anchor',
        'anchor_scope_review',
    }
    missing = required - prompts.keys()
    if missing:
        raise ValueError(f"Missing prompt files in {directory}: {', '.join(sorted(missing))}")
    return Pipeline(config, prompts)
