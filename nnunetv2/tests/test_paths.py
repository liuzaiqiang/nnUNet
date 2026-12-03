import os
import unittest
from unittest.mock import patch

from nnunetv2.paths import nnUNet_preprocessed, nnUNet_raw, nnUNet_results, DEFAULT_DATA_ROOT, PROJECT_DIR, DEFAULT_PRETRAINED_ROOT, resolve_pretrained_weight
from nnunetv2.utilities.dataset_name_id_conversion import find_candidate_datasets


class TestPaths(unittest.TestCase):
    def setUp(self):
        # 原作者的未设置环境变量测试仍保留，通过临时禁用本分支新增的默认值模拟原行为。
        for entry in (nnUNet_raw, nnUNet_preprocessed, nnUNet_results):
            p = patch.object(entry, 'default', None)
            p.start()
            self.addCleanup(p.stop)

    def test_missing_env_var_only_raises_when_converted_to_path(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('nnUNet_raw', None)
            self.assertFalse(nnUNet_raw.is_set())
            with self.assertRaisesRegex(RuntimeError, 'nnUNet_raw is not defined'):
                os.fspath(nnUNet_raw)

    def test_env_var_is_resolved_lazily(self):
        with patch.dict(os.environ, {'nnUNet_raw': '/tmp/nnunet_raw_test'}, clear=False):
            self.assertTrue(nnUNet_raw.is_set())
            self.assertEqual(os.fspath(nnUNet_raw), '/tmp/nnunet_raw_test')

    def test_dataset_lookup_tolerates_missing_env_vars(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('nnUNet_raw', None)
            os.environ.pop('nnUNet_preprocessed', None)
            os.environ.pop('nnUNet_results', None)
            self.assertEqual(len(find_candidate_datasets(999)), 0)

    def test_env_path_equality(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('nnUNet_raw', None)
            os.environ.pop('nnUNet_preprocessed', None)
            self.assertEqual(nnUNet_raw, None)
            self.assertNotEqual(nnUNet_raw, '/some/path')
            os.environ['nnUNet_raw'] = '/same/path'
            self.assertEqual(nnUNet_raw, '/same/path')
            self.assertNotEqual(nnUNet_raw, '/other/path')
            os.environ['nnUNet_preprocessed'] = '/same/path'
            self.assertEqual(nnUNet_raw, nnUNet_preprocessed)
            os.environ['nnUNet_preprocessed'] = '/other/path'
            self.assertNotEqual(nnUNet_raw, nnUNet_preprocessed)


class TestCheckoutDefaults(unittest.TestCase):
    def test_pretrained_defaults_and_override(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_pretrained_weight("checkpoint.pth"), str(DEFAULT_PRETRAINED_ROOT / "checkpoint.pth"))
            self.assertEqual(resolve_pretrained_weight("/tmp/checkpoint.pth"), "/tmp/checkpoint.pth")
        with patch.dict(os.environ, {"PRETRAINED_DIR": "/tmp/shared_weights"}, clear=True):
            self.assertEqual(resolve_pretrained_weight("checkpoint.pth"), "/tmp/shared_weights/checkpoint.pth")

    def test_shared_paths(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(os.fspath(nnUNet_raw), str(DEFAULT_DATA_ROOT / 'nnUNet_raw'))
            self.assertEqual(os.fspath(nnUNet_preprocessed), str(DEFAULT_DATA_ROOT / 'nnUNet_preprocessed'))
            self.assertEqual(os.fspath(nnUNet_results), str(PROJECT_DIR / 'model_pth'))
            self.assertEqual(DEFAULT_DATA_ROOT, (PROJECT_DIR / '../../../../data').resolve())


if __name__ == '__main__':
    unittest.main()
