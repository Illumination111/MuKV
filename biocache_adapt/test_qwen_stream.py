"""CPU integration tests using real, randomly initialized tiny Qwen2.5-VL.

Exercises the native vision encoder and decoder, GQA/MRoPE, compression,
retrieval/quantization, repeated query isolation, and streaming tail handling.
No 7B weights or benchmark data are required.
"""
import json
import os
import unittest
from unittest.mock import patch

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from .mukv_ops import fft_importance, grid_subblocks, rank_grid_blocks
from .qwen_stream import QwenStreamAdapter, StreamConfig, limit_cpu, pairs, parse_answer, storage_report, retrieval_cache

MODEL = os.environ.get('MUKV_TEST_PROCESSOR', '/publicdata/model/Qwen2.5-VL-7B-Instruct')


def tensors(value):
    from transformers.cache_utils import DynamicCache
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, DynamicCache):
        yield from tensors(pairs(value))
    elif isinstance(value, dict):
        for child in value.values():
            yield from tensors(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from tensors(child)


class GridOperatorTests(unittest.TestCase):
    @staticmethod
    def native_grid(t, h, w):
        axes = torch.meshgrid(torch.arange(t), torch.arange(h), torch.arange(w), indexing='ij')
        return torch.tensor([[t, h * 2, w * 2]]), torch.stack(axes).reshape(3, 1, -1) + 10

    def test_native_quadrants_are_coordinate_based_and_exact(self):
        for t, h, w, counts in ((1, 10, 18, [45] * 4), (4, 5, 7, [12, 9, 8, 6]),
                                (1, 1, 5, [3, 2]), (1, 1, 1, [1])):
            with self.subTest(grid=(t, h, w)):
                grid, positions = self.native_grid(t, h, w)
                order = torch.arange(h * w).flip(0).repeat(t) + torch.arange(t).repeat_interleave(h * w) * h * w
                positions = positions[..., order]
                units, size = grid_subblocks(grid, positions, 2)
                self.assertEqual((len(units), size), (t, h * w))
                for i, blocks in enumerate(units):
                    self.assertEqual([len(x) for x in blocks], counts)
                    self.assertEqual(torch.cat(blocks).sort().values.tolist(), list(range(size)))
                    for block in blocks:
                        spatial = positions[1:, 0, block + i * size] - 10
                        self.assertEqual(torch.unique(spatial[0] >= (h+1)//2).numel(), 1)
                        self.assertEqual(torch.unique(spatial[1] >= (w+1)//2).numel(), 1)
                if size > 1:
                    positions[:, :, 0] = positions[:, :, 1]
                    with self.assertRaisesRegex(ValueError, 'spatial coordinates'):
                        grid_subblocks(grid, positions, 2)

    def test_fft_matches_high_pass_reference_and_handles_constant_and_short_blocks(self):
        for n in (1, 2, 45, 180, 720):
            self.assertTrue(torch.equal(fft_importance(torch.full((1, 3, n, 4), 0.13)), torch.zeros(n)))
        generator = torch.Generator().manual_seed(11)
        keys = torch.randn(1, 3, 45, 4, generator=generator)
        spectrum = torch.fft.rfft(keys.mean(dim=(0, 1)).T, dim=-1)
        magnitudes = spectrum.abs()
        magnitudes[:, :magnitudes.shape[-1] // 2] = 0
        scores = torch.fft.irfft(magnitudes * torch.exp(1j * spectrum.angle()), n=45).abs().mean(0)
        expected = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)
        torch.testing.assert_close(fft_importance(keys), expected)

    def test_rerank_promotes_contextual_candidate_and_handles_empty_coarse(self):
        small = {'repr_vectors': [torch.tensor(v) for v in ([1., 0.], [.8, .6], [-1., 0.])]}
        coarse = {'repr_vectors': [torch.tensor([0., 1.])]}
        q = torch.tensor([1., 0.])
        self.assertEqual(rank_grid_blocks([small, small, coarse], q, (1, 1, 1), True, (.3, .3), 5),
                         [(2, [1]), (2, [1]), (1, [0])])
        self.assertEqual(rank_grid_blocks([small, small, coarse], q, (1, 1, 1), False, (.3, .3), 5),
                         [(1, [0]), (1, [0]), (1, [0])])
        self.assertEqual(rank_grid_blocks([small, small, coarse], q, (1, 0, 0), True, (.3, .3), 5),
                         [(2, [0]), (0, []), (0, [])])


class NativeQwenTests(unittest.TestCase):
    def setUp(self):
        limit_cpu()
        torch.manual_seed(11)
        cfg = Qwen2_5_VLConfig(
            text_config={'vocab_size': 152064, 'hidden_size': 56, 'intermediate_size': 64,
                         'num_hidden_layers': 2, 'num_attention_heads': 7, 'num_key_value_heads': 1,
                         'max_position_embeddings': 8192, 'use_sliding_window': False,
                         'rope_scaling': {'type': 'mrope', 'mrope_section': [2, 1, 1]}},
            vision_config={'depth': 2, 'hidden_size': 32, 'intermediate_size': 64, 'num_heads': 4,
                           'out_hidden_size': 56, 'tokens_per_second': 2, 'patch_size': 14, 'spatial_merge_size': 2,
                           'temporal_patch_size': 2, 'fullatt_block_indexes': [1], 'window_size': 112},
            image_token_id=151655, video_token_id=151656,
            vision_start_token_id=151652, vision_end_token_id=151653)
        model = Qwen2_5_VLForConditionalGeneration(cfg)
        model.config.text_config._attn_implementation = 'sdpa'
        model.config.vision_config._attn_implementation = 'sdpa'
        model.generation_config.eos_token_id = [151643, 151645]
        processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True, min_pixels=784, max_pixels=12544)
        config = StreamConfig(device='cpu', max_pixels=12544, max_new_tokens=3, recent_tokens=16,
                              retain_tokens=4, group_size=4, retrieval_tokens=8,
                              short_pairs=1, long_pairs=2, granularities=(4, 8, 16),
                              keep_ratios=(.7, .5, .3), granularity_topks=(2, 1, 1))
        self.adapter = QwenStreamAdapter(model, processor, config)
        self.adapter.open_stream('native-integration')
        self.adapter.config.cache_tokens = self.adapter.system_cache.get_seq_length() + 48

    def tearDown(self):
        self.adapter.dispose()

    def test_stream_compress_retrieve_and_query_isolation(self):
        a = self.adapter
        for i in range(16):
            a.push_frames([(float(i), Image.new('RGB', (112, 112), (i*13 % 255, 40, 190)))])
        state = [t.clone() for t in tensors(a.persistent_state())]
        text1 = a.answer('What appears in the video?', query_time=15.)
        tokens1 = list(a.last_answer['token_ids'])
        text2 = a.answer('What appears in the video?', query_time=15.)
        self.assertEqual(tokens1, a.last_answer['token_ids'])
        self.assertEqual(text1, text2)
        after = list(tensors(a.persistent_state()))
        self.assertEqual(len(state), len(after))
        for before, now in zip(state, after):
            self.assertTrue(torch.equal(before, now), 'query mutated persistent tensor')
        self.assertTrue(all(not p.requires_grad for p in a.model.parameters()))
        self.assertLessEqual(len(__import__('os').sched_getaffinity(0)), 2)
        self.assertGreater(a.report()['persistent']['total'], 0)
        self.assertLess(a.report()['static_extra']['total'], 100000)
        if 'InfiniPot' in a.policy.name or 'LiveVLM' in a.policy.name:
            self.assertLessEqual(a.policy.cache.get_seq_length(), a.config.cache_tokens)
        if 'LiveVLM' in a.policy.name:
            self.assertTrue(any(t['available_chunks'] > t['selected_chunks'] > 0
                                for t in a.policy.selection_trace))
        if 'DSCache' in a.policy.name:
            self.assertGreater(a.policy.evictions, 0)
            self.assertEqual(len(a.policy.short), 1)
        if 'MuKV' in a.policy.name:
            self.assertTrue(all(len(x['keys']) > 0 for x in a.policy.store.kv_stores.values()))
        if 'StreamingTOM' in a.policy.name:
            self.assertTrue(a.policy.oqm.quantized_storage['stream'][0])
            self.assertTrue(a.policy.selection_trace)
        with self.assertRaises(ValueError):
            a.answer('Question before known history', query_time=3.)
        with self.assertRaises(ValueError):
            a.push_frames([(15., Image.new('RGB', (112, 112)))])
        a.push_frames([(16., Image.new('RGB', (112, 112)))])
        self.assertEqual(len(a.pending), 1)
        pending = a.pending[0]
        a.answer('Describe the last frame.', query_time=16.)
        self.assertIs(a.pending[0], pending)
        self.assertEqual(a.frames_seen, 17)
        report = a.close_stream()
        self.assertEqual(report['frames_seen'], 17)
        a.open_stream('second-video')
        self.assertEqual(a.frames_seen, 0)
        self.assertEqual(len(a.pending), 0)
        a.close_stream()
        print(json.dumps({'method': a.policy.name, 'validation': 'native tiny Qwen vision + decoder',
                          'persistent_bytes': report['persistent'], 'status': 'passed'}))

    def test_native_retrieval_mask_is_causal(self):
        a = self.adapter
        selected = []
        masks = []
        def select(i, q):
            selected.append((i, q.clone()))
            k, v = pairs(a.system_cache)[i]
            return k[:, :, :2].clone(), v[:, :, :2].clone()
        cache = retrieval_cache(a.system_cache, select)
        def inspect_mask(module, args, kwargs):
            masks.append(kwargs['attention_mask'].clone())
        handle = a.text_model.layers[-1].self_attn.register_forward_pre_hook(inspect_mask, with_kwargs=True)
        try:
            ids = torch.tensor([[50, 51, 52]], device=a.device)
            pos = torch.arange(a.next_position, a.next_position+3).view(1, 1, -1).expand(3, 1, -1)
            output = a.forward(a.embedding(ids), cache, pos)
        finally:
            handle.remove()
        self.assertEqual(len(selected), 2)
        self.assertEqual(output.past_key_values.get_seq_length(), 5)
        self.assertEqual(masks[0].shape, (1, 1, 3, 5))
        self.assertEqual(float(masks[0][0, 0, 0, 2]), 0.)
        self.assertLess(float(masks[0][0, 0, 0, 3]), -1e10)
        self.assertLess(float(masks[0][0, 0, 1, 4]), -1e10)
        self.assertTrue(torch.isfinite(output.last_hidden_state).all())

    def test_dialogue_future_guard_and_total_budget(self):
        a = self.adapter
        a.inject_dialogue(2., 'user', 'Remember the red object.')
        with self.assertRaises(ValueError):
            a.answer('Which object?', query_time=1.)
        a.answer('Which object?', query_time=2.)
        self.assertIsNone(a.temporary_state()['active_query_kv'])
        self.assertEqual(len(a.dialogue_events), 1)
        a.reset()
        self.assertEqual(len(a.dialogue_events), 0)
        self.assertIsNotNone(a.system_cache)
        a.answer('New stream state?', query_time=0.)
        a.config.total_budget_bytes = 1
        with self.assertRaises(MemoryError):
            a.push_frames([(3., Image.new('RGB', (112, 112)))])
        self.assertIsNotNone(a.report()['budget_violation'])

    def test_video_positions_follow_real_pts(self):
        a = self.adapter
        image = Image.new('RGB', (112, 112))
        features, positions, grid = a._prepare_pair([(4., image), (5., image)])
        self.assertEqual(features.shape, (1, 16, 56))
        self.assertTrue((positions[0] == a.video_origin + 8).all())
        self.assertEqual(int(positions[1].min()), a.video_origin)
        self.assertEqual(int(positions[1].max()), a.video_origin + 3)
        self.assertEqual(grid.tolist(), [[1, 8, 8]])

    def test_native_streamingbench_grid_keeps_4_18_576_per_full_block(self):
        a = self.adapter
        a.close_stream()
        a.config.grid_aligned = True
        a.config.keep_ratios = (.1, .1, .8)
        a.config.granularity_topks = (20, 32, 12)
        a.config.max_pixels = 153664
        a.open_stream('benchmark-grid')
        image = Image.new('RGB', (504, 280))
        a.push_frames([(float(i), image) for i in range(8)])
        archive = a.policy.store.kv_stores
        for scale, count, size, kept in (('spatial', 16, 45, 4), ('frame', 4, 180, 18), ('clip', 1, 720, 576)):
            stats = archive[scale]['compression_stats']
            self.assertEqual(len(stats), count)
            self.assertTrue(all((s['original_tokens'], s['kept_tokens']) == (size, kept) for s in stats))
        a.answer('What do you see?')
        count = a.report()['retrieval']['visual_tokens']
        self.assertEqual(count, 16 * 4 + 4 * 18 + 576)

    def test_grid_archive_retention_tail_accounting_and_chronological_kv(self):
        a = self.adapter
        a.close_stream()
        a.config.grid_aligned = True
        a.config.keep_ratios = (.1, .1, .8)
        a.config.granularity_topks = (20, 32, 12)
        a.open_stream('grid-aligned')
        # Merged 3×5 grid; includes every edge on both odd axes.
        image = Image.new('RGB', (140, 84))
        for i in range(7):
            a.push_frames([(float(i), image)])
        archive = a.policy.store.kv_stores
        self.assertEqual([len(b['keys']) for b in archive.values()], [12, 3, 0])
        before = [t.clone() for t in tensors(a.persistent_state())]
        a.answer('What color is it?')
        tail_report = a.report()['retrieval']
        self.assertEqual(tail_report['pending_clip_units'], 3)
        self.assertEqual(tail_report['pending_clip_tokens'], 36)
        self.assertEqual(tail_report['singleton_tokens'], 15)
        self.assertEqual(tail_report['archive_tokens'], 15)
        self.assertEqual(tail_report['visual_tokens'], 66)
        a.answer('What happens next?')
        after = list(tensors(a.persistent_state()))
        self.assertEqual(len(before), len(after))
        for old, new in zip(before, after):
            torch.testing.assert_close(old, new, rtol=0, atol=0)

        a.push_frames([(7., image)])
        self.assertEqual([len(b['keys']) for b in archive.values()], [16, 4, 1])
        self.assertEqual(len(a.policy.clip_units), 0)
        self.assertEqual([s['original_tokens'] for s in archive['spatial']['compression_stats']][:4], [6, 4, 3, 2])
        self.assertEqual([s['kept_tokens'] for s in archive['frame']['compression_stats']], [1] * 4)
        self.assertEqual(archive['clip']['compression_stats'][0]['original_tokens'], 60)
        self.assertEqual(archive['clip']['compression_stats'][0]['kept_tokens'], 48)
        ids = torch.cat([ids for b in archive.values() for ids in b['token_indices']])
        self.assertGreaterEqual(int(ids.min()), 0)
        self.assertLess(int(ids.max()), 60)
        with torch.inference_mode():
            cache = a.policy.query_cache(a, a.embedding(torch.tensor([[50, 51]])))
        order = ids.argsort(stable=True)
        prefix = a.system_cache.get_seq_length()
        for layer, (k, v) in enumerate(pairs(cache)):
            for kind, data in enumerate((k, v)):
                # Ties are across scales only, and stable sorting preserves
                # scale order for the copies of each source position.
                archived = torch.cat([kv[layer][kind] for b in archive.values() for kv in b['keys']], 2)
                expected = archived.index_select(2, order)
                torch.testing.assert_close(data[:, :, prefix:], expected, rtol=0, atol=0)
        report = a.report()['retrieval']
        self.assertEqual(report['visual_tokens'], 68)
        self.assertEqual(report['duplicate_visual_tokens'], 68 - ids.unique().numel())
        self.assertEqual([x['selected_tokens'] for x in report['scales'].values()], [16, 4, 48])
        self.assertEqual(report['archive_kv_bytes'],
                         sum(t.numel() * t.element_size() for b in archive.values() for t in tensors(b['keys'])))
        self.assertEqual(report['archive_kv_cpu_to_device_bytes'], 0)

    def test_prompt_priority_and_safe_fallback_option_normalization(self):
        a = self.adapter
        question = 'What appears?'
        prompt = f'Instructions\n{question}\nA. A compass.\nB. A map.\n\nThe best option is:'
        start = prompt.index(question)
        supplied = {'question': question, 'prompt': prompt, 'question_span': [start, start + len(question)],
                    'options': ['A. A compass.', 'B. A map.']}
        a.close_stream()
        a.config.grid_aligned = True
        a.open_stream('prompt')
        with patch.object(a.processor, 'tokenizer', wraps=a.processor.tokenizer) as tokenizer:
            a.answer(supplied)
            self.assertEqual([call.args[0] for call in tokenizer.call_args_list],
                             [a._question_prompt(prompt), question])
            tokenizer.reset_mock()
            a.answer({**supplied, 'question_span': [0, start]})
            self.assertEqual(tokenizer.call_args_list[-1].args[0], question)
            tokenizer.reset_mock()
            a.answer('What appears?', options=['A. A compass.', '(B) B. B. King', '3.14'])
            self.assertIn('A. A compass.\nB. B. B. King\nC. 3.14\n', tokenizer.call_args_list[0].args[0])

    def test_strict_parser_and_storage_aliases(self):
        self.assertTrue(parse_answer('A,C', ['a', 'b', 'c'], True)['valid'])
        self.assertFalse(parse_answer('A,C', ['a', 'b', 'c'])['valid'])
        self.assertFalse(parse_answer('A or B', ['a', 'b'])['valid'])
        x = torch.zeros(100)
        self.assertEqual(storage_report([x, x[:2]])['cpu'], 400)
        self.assertEqual(storage_report([x.clone(), x.clone()])['cpu'], 800)


if __name__ == '__main__':
    unittest.main()
