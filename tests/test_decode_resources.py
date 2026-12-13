import unittest
from dataclasses import replace
from ember.research.decode_resources import DecodeRecipe, require_replay_plan, validate_resources


class DecodeResourceTests(unittest.TestCase):
    def setUp(self):
        self.recipe = DecodeRecipe(39, 16, 2, 128, False)
        self.resources = {name: dict(owner=1, device=1, address=4096 + i*16777216,
                                    bytes=size, dtype=dtype, contiguous=True)
            for i, (name, size, dtype) in enumerate([
                ('float_workspace', 32*1024*1024, 'torch.uint8'),
                ('int_workspace', 8*1024*1024, 'torch.uint8'),
                ('indptr', 160, 'torch.int32'), ('indices', 4096, 'torch.int32'),
                ('last_page_len', 156, 'torch.int32')])}

    def test_current_local_resources_and_rank_independent_recipe(self):
        validate_resources(self.recipe, 1, self.resources)
        self.assertEqual(self.recipe.identity, replace(self.recipe).identity)

    def test_wrong_owner_and_missing_resource(self):
        self.resources['indptr']['owner'] = 0
        with self.assertRaises(ValueError):
            validate_resources(self.recipe, 1, self.resources)
        del self.resources['indptr']
        with self.assertRaises(ValueError):
            validate_resources(self.recipe, 1, self.resources)

    def test_bounds_dtype_and_variant(self):
        for field, value in [('bytes', 4), ('dtype', 'torch.int64'), ('contiguous', False)]:
            old = self.resources['indptr'][field]
            self.resources['indptr'][field] = value
            with self.assertRaises(ValueError):
                validate_resources(self.recipe, 1, self.resources)
            self.resources['indptr'][field] = old
        with self.assertRaises(ValueError):
            validate_resources(replace(self.recipe, tensor_cores=True), 1, self.resources)

    def test_replay_requires_live_plan(self):
        with self.assertRaises(RuntimeError):
            require_replay_plan(self.recipe, None)
        require_replay_plan(self.recipe, [1, 2, 3])

    def test_unsupported_backend_and_geometry_rejected(self):
        for change in [dict(backend='cudnn'), dict(page_size=16), dict(head_dim=256),
                       dict(batch=0), dict(qo_heads=3)]:
            with self.assertRaises(ValueError):
                replace(self.recipe, **change).validate()


if __name__ == '__main__':
    unittest.main()
