import yaml
import json
from pathlib import Path
import tempfile
import unittest
from c3edit_agent.runner import load_pipeline
from c3edit_agent.parameters import ALGORITHM
ROOT = Path(__file__).resolve().parents[1]


class ConfigurationLoading(unittest.TestCase):

    def test_custom_prompts_resolve_from_config_directory(self):
        config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
        config['api']['endpoint'] = 'unused'
        config['editor']['model_path'] = 'unused-model'
        config['sam']['checkpoint'] = 'unused-checkpoint'
        config['prompts_dir'] = 'custom_prompts'
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'custom_prompts'
            folder.mkdir()
            for source in (ROOT / 'prompts').glob('*.txt'):
                (folder / source.name).write_bytes(source.read_bytes())
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(set(load_pipeline(path).prompts), {p.stem for p in folder.glob('*.txt')})
            current_names = {p.stem for p in folder.glob('*.txt')}
            for current, previous in [
                ('anchor_scope_review', 'anchor_v2'),
                ('instruction_enhancement_plan', 'explicit_plan'),
                ('multi_step_decomposition_plan', 'progressive_plan'),
            ]:
                (folder / (current + '.txt')).rename(folder / (previous + '.txt'))
            self.assertEqual(set(load_pipeline(path).prompts), current_names)
            (folder / 'verify.txt').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing prompt files.*verify'):
                load_pipeline(path)
            config['prompts_dir'] = 'missing_prompts'
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(FileNotFoundError, 'Prompt directory not found'):
                load_pipeline(path)

    def test_yaml_float_types_through_real_public_loader(self):
        config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
        config['api']['endpoint'] = 'unused'
        config['editor']['model_path'] = 'unused-model'
        config['sam']['checkpoint'] = 'unused-checkpoint'
        config['prompts_dir'] = str(ROOT / 'prompts')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            pipeline = load_pipeline(path)
            self.assertEqual(pipeline.config['algorithm'], ALGORITHM)
            self.assertIsInstance(
                pipeline.config['algorithm']['registration']['ecc_epsilon'],
                float
            )
            self.assertNotIn('reasoning_monitor', pipeline.config)

    def test_yaml_configuration_still_loads(self):
        import yaml
        config = yaml.safe_load((ROOT / 'configs/default.yaml').read_text())
        config['api']['endpoint'] = 'unused'
        config['editor']['model_path'] = 'unused-model'
        config['sam']['checkpoint'] = 'unused-checkpoint'
        config['prompts_dir'] = str(ROOT / 'prompts')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.yaml'
            path.write_text(yaml.safe_dump(config))
            self.assertEqual(load_pipeline(path).config['algorithm'], ALGORITHM)
