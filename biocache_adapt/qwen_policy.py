"""MuKV multi-granularity CPU archive and query-dependent retrieval for Qwen."""
import time

import torch
from .mukv_ops import (MuKVMultiGrainKVCache, TokenSelector, fft_importance, grid_subblocks,
                       normalize_importance, rank_grid_blocks)
from .qwen_stream import clone_cache, slice_cache, cache_from, concat_cache, pairs


class Policy:
    name = 'MuKV/Qwen2.5-VL'
    grid_scales = ('spatial', 'frame', 'clip')

    def __init__(self, config):
        self.config = config
        self.selector = TokenSelector()
        self.selector.dedup_enabled = True
        self.reset()

    def reset(self):
        self.linear_state = None
        self.store = None
        self.pending = {} if self.config.grid_aligned else dict.fromkeys(self.config.granularities)
        self.clip_units = []
        self.source_length = 0
        self.selection_trace = {}
        self.retrieval_report = None

    def initialize(self, engine):
        scales = self.grid_scales if self.config.grid_aligned else self.config.granularities
        self.store = MuKVMultiGrainKVCache(list(scales), str(engine.device))

    def _encode_block(self, engine, features, positions, gran, archive=True):
        prefix = engine.system_cache.get_seq_length()
        output = engine.forward(features, clone_cache(engine.system_cache), positions, attentions=True)
        full = pairs(slice_cache(output.past_key_values, prefix))
        scores = output.attentions[-1].float().mean(0).mean(0).sum(0)[prefix:]
        ratio = self.config.keep_ratios[self.config.granularities.index(gran)]
        target = max(1, int(features.shape[1] * ratio))
        selected = self.selector._select_tokens_with_dedup(full, scores, target, .90).sort().values
        compressed = [(k[:, :, selected].contiguous(), v[:, :, selected].contiguous()) for k, v in full]
        if archive:
            representative = compressed[-1][0].mean(2).flatten()
            self.store.store_kv_cache(gran, compressed, representative, selected,
                                     {'original_tokens': features.shape[1], 'kept_tokens': selected.numel(),
                                      'timestamp_position': int(positions[0, 0, 0])})
        return cache_from(compressed)

    def ingest(self, engine, features, positions, grid):
        if self.config.grid_aligned:
            return self._ingest_grid(engine, features, positions, grid)
        if hasattr(engine.system_cache, 'linear_state'):
            # Independently encoded retrieval blocks cannot compose recurrent states.
            # Advance one fixed-size chronological state with prefix-only dense context.
            context = clone_cache(engine.system_cache)
            if self.linear_state is not None:
                context.linear_state = self.linear_state
            self.linear_state = engine.forward(features, context, positions).past_key_values.linear_state
        for gran in self.config.granularities:
            old = self.pending[gran]
            data = features if old is None else torch.cat((old[0], features), 1)
            pos = positions if old is None else torch.cat((old[1], positions), 2)
            while data.shape[1] >= gran:
                self._encode_block(engine, data[:, :gran], pos[:, :, :gran], gran)
                data, pos = data[:, gran:], pos[:, :, gran:]
            self.pending[gran] = (data.clone(), pos.clone()) if data.shape[1] else None

    def query_cache(self, engine, embeddings, question_embeddings=None, question_start=None):
        if self.config.grid_aligned:
            return self._query_grid(engine, question_embeddings if question_embeddings is not None else embeddings,
                                    question_start)
        length = embeddings.shape[1]
        pos = torch.arange(engine.next_position, engine.next_position + length, device=engine.device).view(1, 1, -1).expand(3, 1, -1)
        output = engine.forward(embeddings, clone_cache(engine.system_cache), pos)
        query = pairs(output.past_key_values)[-1][0][:, :, -1].flatten()
        caches = [clone_cache(engine.system_cache)]
        self.selection_trace = {}
        for gran, topk in zip(self.config.granularities, self.config.granularity_topks):
            retrieved = self.store.retrieve_kv_cache(gran, query, topk)
            self.selection_trace[gran] = len(retrieved)
            caches.extend(cache_from(block) for block in retrieved)
            remainder = self.pending[gran]
            if remainder is not None:
                caches.append(self._encode_block(engine, *remainder, gran, archive=False))
        result = concat_cache(caches)
        if self.linear_state is not None:
            result.linear_state = self.linear_state
        return result

    def _encode_grid_block(self, engine, features, positions, scale, source_ids, *, archive=True):
        prefix = engine.system_cache.get_seq_length()
        output = engine.forward(features, clone_cache(engine.system_cache), positions, attentions='last')
        # Views are only used for scoring; index_select below owns compact K/V.
        full = [(k[:, :, prefix:], v[:, :, prefix:]) for k, v in pairs(output.past_key_values)]
        scores = output.attentions[-1].float().mean(dim=(0, 1)).sum(dim=0)[prefix:]
        scale_index = self.grid_scales.index(scale)
        if self.config.grid_fft:
            weight = self.config.grid_attention_weights[scale_index]
            scores = weight * normalize_importance(scores) + (1 - weight) * fft_importance(full[-1][0])
        target = max(1, int(features.shape[1] * self.config.keep_ratios[scale_index]))
        if self.config.grid_dedup:
            # Match the opt-in upstream ablation; it may keep fewer than target.
            selected = self.selector._select_tokens_with_dedup(full, scores, target, .90)
        else:
            selected = scores.argsort(descending=True, stable=True)[:target]
        selected = selected.sort().values
        compressed = [(k.index_select(2, selected), v.index_select(2, selected)) for k, v in full]
        retained_ids = source_ids[selected.cpu()]
        if archive:
            representative = compressed[-1][0].mean(dim=2).flatten()
            self.store.store_kv_cache(scale, compressed, representative, retained_ids,
                                     {'original_tokens': features.shape[1], 'kept_tokens': selected.numel(),
                                      'timestamp_position': int(positions[0, 0, 0])})
        return retained_ids, compressed

    def _ingest_grid(self, engine, features, positions, grid):
        merge_size = engine.model.config.vision_config.spatial_merge_size
        units, length = grid_subblocks(grid, positions, merge_size)
        if len(units) * length != features.shape[1]:
            raise ValueError('native video features do not match the merged grid')
        for i, subblocks in enumerate(units):
            span = slice(i * length, (i + 1) * length)
            unit, pos = features[:, span], positions[:, :, span]
            ids = torch.arange(self.source_length, self.source_length + length, device='cpu')
            for block in subblocks:
                indices = block.to(features.device)
                self._encode_grid_block(engine, unit.index_select(1, indices), pos.index_select(2, indices),
                                        'spatial', ids[block])
            self._encode_grid_block(engine, unit, pos, 'frame', ids)
            # Own compact buffers even if this unit came from a multi-unit input.
            self.clip_units.append((unit.clone(), pos.clone(), ids))
            self.source_length += length
            if len(self.clip_units) == 4:
                self._encode_pending_clip(engine, archive=True)
                self.clip_units.clear()

    def _encode_pending_clip(self, engine, *, archive):
        features, positions, ids = zip(*self.clip_units)
        return self._encode_grid_block(engine, torch.cat(features, 1), torch.cat(positions, 2),
                                       'clip', torch.cat(ids), archive=archive)

    def _query_grid(self, engine, embeddings, question_start):
        if engine.device.type == 'cuda':
            torch.cuda.synchronize(engine.device)
        start = time.perf_counter()
        pos = engine.next_position if question_start is None else question_start
        positions = torch.arange(pos, pos + embeddings.shape[1], device=engine.device)
        positions = positions.view(1, 1, -1).expand(3, 1, -1)
        output = engine.forward(embeddings, clone_cache(engine.system_cache), positions)
        query = pairs(output.past_key_values)[-1][0][:, :, -1].flatten()
        stores = [self.store.kv_stores[scale] for scale in self.grid_scales]
        ranking = rank_grid_blocks(stores, query, self.config.granularity_topks, self.config.grid_rerank,
                                   self.config.grid_rerank_weights, self.config.grid_rerank_top_n)
        selection, blocks = {}, []
        archive_bytes = 0
        for scale, store, (candidate_count, indices) in zip(self.grid_scales, stores, ranking):
            lengths = [store['token_indices'][i].numel() for i in indices]
            selection[scale] = {'available_blocks': len(store['keys']), 'candidate_blocks': candidate_count,
                                'selected_blocks': len(indices), 'selected_tokens': sum(lengths),
                                'selected_block_ids': sorted(indices)}
            for i in indices:
                kv = store['keys'][i]
                archive_bytes += sum(t.numel() * t.element_size() for layer in kv for t in layer)
                blocks.append((store['token_indices'][i], kv))

        pending_tokens = 0
        # A partial clip is visible to this query only. It never writes to the
        # archive or competes with the Top-K of complete historical clip blocks.
        if self.clip_units and self.config.granularity_topks[-1]:
            pending_ids, pending_kv = self._encode_pending_clip(engine, archive=False)
            pending_tokens = pending_ids.numel()
            blocks.append((pending_ids, pending_kv))

        system = pairs(engine.system_cache)
        prefix = engine.system_cache.get_seq_length()
        if blocks:
            ids = torch.cat([ids for ids, _ in blocks])
            order = torch.cat((torch.arange(prefix, device='cpu'), ids.argsort(stable=True) + prefix)).to(engine.device)
            # Apply the same chronological order to K and V in every layer.
            # CUDA only receives the final selections, one layer at a time.
            result = cache_from([
                (torch.cat([k] + [kv[i][0].to(engine.device) for _, kv in blocks], dim=2).index_select(2, order),
                 torch.cat([v] + [kv[i][1].to(engine.device) for _, kv in blocks], dim=2).index_select(2, order))
                for i, (k, v) in enumerate(system)
            ])
            unique = ids.unique().numel()
        else:
            result, unique = clone_cache(engine.system_cache), 0
        if engine.device.type == 'cuda':
            torch.cuda.synchronize(engine.device)
        visual = result.get_seq_length() - prefix
        self.retrieval_report = {
            'scales': selection,
            'archive_tokens': visual - pending_tokens,
            'pending_clip_units': len(self.clip_units),
            'pending_clip_tokens': pending_tokens,
            'singleton_tokens': 0,
            'visual_tokens': visual,
            'unique_visual_tokens': unique,
            'duplicate_visual_tokens': visual - unique,
            'prefix_tokens': prefix,
            'archive_kv_bytes': archive_bytes,
            'archive_kv_cpu_to_device_bytes': archive_bytes if engine.device.type == 'cuda' else 0,
            'retrieval_seconds': time.perf_counter() - start,
        }
        return result

    def state(self):
        if self.config.grid_aligned:
            return {'cpu_archive': None if self.store is None else self.store.kv_stores,
                    'uncommitted_clip_units': self.clip_units, 'source_length': self.source_length}
        return {'linear_state': self.linear_state, 'cpu_archive': None if self.store is None else self.store.kv_stores,
                'uncommitted_scale_tails': self.pending, 'retrieval_trace': self.selection_trace}
