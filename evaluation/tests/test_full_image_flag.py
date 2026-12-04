"""Offline integration checks for force_full_image_mask annotation routing."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pipeline'))
import run_pipeline as pipeline
from utils import load_benchmark


class FullImageFlagTests(unittest.TestCase):
    def run_fixture(self, flag=True, mixed=False, grounding_error=False):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'edited').mkdir()
            rows = []
            for cid in range(1, 3 if mixed else 2):
                record = dict(id=cid, mapping_id=f'case-{cid}', img_path=f'{cid}.png',
                              operations_num=1, difficulty_level='easy', final_instruction='Change color.',
                              parsed_output={'edit_plan': [dict(operation_type='Color Change',
                                  atomic_instruction='Change color.', check_question='Changed?')]})
                if cid == 1 and flag is not None:
                    record['force_full_image_mask'] = flag
                rows.append(record)
                Image.new('RGB', (16,16)).save(root/f'{cid}.png')
                # Forced case deliberately has a different aspect ratio.
                Image.new('RGB', (32,16) if cid == 1 and flag is True else (16,16)).save(root/'edited'/f'{cid}.png')
            (root/'benchmark.json').write_text(json.dumps(rows))
            (root/'prompt.md').write_text('test')
            if mixed or flag is not True:
                (root/'masks').mkdir()
                Image.new('L',(16,16),0).save(root/'mask.png')
                (root/'masks/manifest.jsonl').write_text('\n'.join(json.dumps(dict(
                    id=r['id'],mapping_id=r['mapping_id'],status='ok',save_mode='case',mask_path='mask.png')) for r in rows))
            config=dict(benchmark=dict(manifest='benchmark.json',source_dir='.',source_masks_dir='masks'),
                grounding=dict(edited_prompt='prompt.md',workers=1),sam2=dict(model_config='test',checkpoint='test'),mask=dict(save_mode='case'),
                judges=dict(tap=dict(prompt='prompt.md'),instruction_following=dict(prompt='prompt.md')))
            (root/'config.yaml').write_text(yaml.safe_dump(config))
            def grounding(**kwargs):
                if grounding_error:
                    raise ConnectionResetError('simulated transport failure')
                return dict(call_status='ok',image_sha256='test',source_image_sha256='test',prompt_sha256='test',operation_results=[dict(operation_idx=1,status='not_present',boxes=[])])
            def tap(**kwargs):
                if kwargs['record']['id'] == 1 and flag is True:
                    with Image.open(kwargs['edited_spotlight_path']) as im:
                        self.assertEqual(im.size,(32,16))
                return dict(id=kwargs['record']['id'],status='ok',score=5)
            with patch.object(sys,'argv',['run_pipeline.py',str(root/'edited'),str(root/'out'),'--config',str(root/'config.yaml')]), \
                 patch.object(pipeline,'ground_edited_image',side_effect=grounding) as ground, \
                 patch.object(pipeline,'SAM2Segmenter') as sam, \
                 patch.object(pipeline,'evaluate_instruction_following',side_effect=lambda **kw:dict(
                     id=kw['record']['id'],status='ok',yes_count=1,total_count=1,score=1.,all_pass=True)) as judge_if, \
                 patch.object(pipeline,'evaluate_tap',side_effect=tap) as judge_tap:
                sam.return_value.segment_operations.return_value={1:np.zeros((16,16),dtype=bool)}
                pipeline.main()
                with (root/'out/metrics.csv').open(encoding='utf-8-sig') as handle:
                    actual=list(csv.DictReader(handle))
                self.assertEqual(judge_if.call_count,len(rows))
                if grounding_error:
                    self.assertEqual(actual[0]['mask_status'],'edited_grounding_error')
                    self.assertEqual(actual[0]['status'],'partial')
                    return
                if flag is True:
                    self.assertEqual(actual[0]['ntc_status'],'no_non_target_region')
                    self.assertEqual(actual[0]['psnr'],'')
                    self.assertEqual(actual[0]['ssim'],'')
                    self.assertEqual(actual[0]['allowed_area_ratio'],'1.0')
                    self.assertEqual(actual[0]['status'],'ok')
                    self.assertEqual(judge_tap.call_count,1)
                    self.assertEqual(ground.call_count,1 if mixed else 0)
                    self.assertEqual(sam.return_value.segment_operations.call_count,1 if mixed else 0)
                else:
                    self.assertEqual(ground.call_count,1)
                    self.assertEqual(actual[0]['ntc_status'],'ok')
                stats=json.loads((root/'out/metrics_statistics.json').read_text())
                self.assertEqual(stats['groups']['Overall']['valid_counts']['SSIM'],1 if mixed or flag is not True else 0)

    def test_forced_without_source_assets_and_with_different_aspect(self):
        self.run_fixture()

    def test_grounding_exception_is_recorded_not_raised(self):
        self.run_fixture(flag=False, grounding_error=True)

    def test_mixed_dataset_routes_only_unflagged_case(self):
        self.run_fixture(mixed=True)

    def test_false_and_missing_flags_preserve_existing_path(self):
        for flag in (False,None):
            with self.subTest(flag=flag): self.run_fixture(flag=flag)

    def test_reject_non_boolean_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            Image.new('RGB',(16,16)).save(root/'1.png')
            for value in ('true',1,None):
                r=dict(id=1,mapping_id='x',img_path='1.png',operations_num=1,
                       parsed_output={'edit_plan':[{}]},force_full_image_mask=value)
                (root/'data.json').write_text(json.dumps([r]))
                with self.assertRaisesRegex(ValueError,'JSON boolean'):
                    load_benchmark(root/'data.json',root,root)


if __name__=='__main__': unittest.main()
