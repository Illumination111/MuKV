"""MuKV archive and selection operators extracted from model/mukv_multigrain_kvcache.py.

Kept separate to avoid importing the LLaVA/FlashAttention backbone for Qwen.
Original repository license applies.
"""
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
import logging
logger = logging.getLogger(__name__)


def grid_subblocks(grid, positions, merge_size):
    """Return source-order index tensors for the nonempty quadrants of each time unit."""
    if grid is None or tuple(grid.shape) != (1, 3):
        raise ValueError('grid-aligned MuKV requires one native video_grid_thw row')
    t, raw_h, raw_w = grid[0].tolist()
    if min(t, raw_h, raw_w, merge_size) < 1 or raw_h % merge_size or raw_w % merge_size:
        raise ValueError('invalid native video grid for the spatial merge size')
    h, w = raw_h // merge_size, raw_w // merge_size
    if tuple(positions.shape) != (3, 1, t * h * w):
        raise ValueError('native video positions do not match the merged grid')
    axes = positions[:, 0].cpu().reshape(3, t, h * w)
    units = []
    for unit in range(t):
        rows, cols = axes[1:, unit]
        rows, cols = rows - rows.min(), cols - cols.min()
        if axes[0, unit].max() != axes[0, unit].min():
            raise ValueError('native temporal coordinates disagree within a merged time unit')
        if (rows.max() != h - 1 or cols.max() != w - 1
                or torch.unique(rows * w + cols).numel() != h * w):
            raise ValueError('native spatial coordinates must cover the merged grid exactly once per time unit')
        # Split each axis in two; the first half owns the extra cell on odd axes.
        quadrant = 2 * (rows >= (h + 1) // 2).long() + (cols >= (w + 1) // 2)
        units.append([idx for q in range(4) if (idx := (quadrant == q).nonzero().flatten()).numel()])
    return units, h * w


def normalize_importance(scores):
    scores = scores.float()
    shifted = scores - scores.min()
    return shifted / (shifted.max() + 1e-8)


def fft_importance(keys):
    """MuKV's high-pass FFT on the ordered token axis of a block, using last-layer K."""
    signal = keys.float().mean(dim=(0, 1)).T.contiguous()
    length = signal.shape[-1]
    if length <= 1:
        return signal.new_zeros(length)
    # Subtract a constant first so constant signals are exactly zero even for
    # odd lengths. Keep the original complex phase in the upper bins.
    spectrum = torch.fft.rfft(signal - signal[..., :1], dim=-1)
    spectrum[..., :max(1, spectrum.shape[-1] // 2)] = 0
    high_pass = torch.fft.irfft(spectrum, n=length, dim=-1)
    return normalize_importance(high_pass.abs().mean(dim=0))


def rank_grid_blocks(stores, query, topks, rerank, weights, context_top_n):
    """Return candidate counts and selected indices without moving any archived KV."""
    query = query.detach().to(device='cpu', dtype=torch.float32)
    scale_data = []
    for store, topk in zip(stores, topks):
        vectors = store['repr_vectors']
        if not vectors or not topk:
            scale_data.append(None)
            continue
        vectors = torch.stack(vectors).float()
        scores = torch.cosine_similarity(vectors, query.unsqueeze(0), dim=-1)
        count = min(len(scores), topk * (2 if rerank else 1))
        indices = scores.argsort(descending=True, stable=True)[:count]
        scale_data.append((indices, scores[indices], vectors[indices]))
    coarse = scale_data[-1]
    context = coarse[2][:context_top_n].mean(dim=0) if rerank and coarse is not None else None
    results = []
    for scale, (data, topk) in enumerate(zip(scale_data, topks)):
        if data is None:
            results.append((0, []))
            continue
        indices, scores, vectors = data
        if context is not None and scale < 2:
            weight = weights[scale]
            consistency = torch.cosine_similarity(vectors, context.unsqueeze(0), dim=-1)
            scores = (1 - weight) * scores + weight * consistency
            indices = indices[scores.argsort(descending=True, stable=True)]
        results.append((len(indices), indices[:topk].tolist()))
    return results


class MuKVMultiGrainKVCache:
    """MuKV 的多粒度 KV-Cache 存储器。"""

    def __init__(self, granularities: List[int], device: str = 'cuda'):
        """
        Args:
            granularities: 粒度列表，如[49, 196, 784]
        """
        self.granularities = granularities
        self.device = device

        # 为每个粒度创建独立的KV-Cache存储
        self.kv_stores = {
            gran: {
                'keys': [],           # List[List[(k, v)]] - 所有blocks的KV
                'repr_vectors': [],   # List[torch.Tensor] - 代表向量
                'token_indices': [],  # List[torch.Tensor] - 保留的token位置
                'compression_stats': []  # List[dict] - 压缩统计
            }
            for gran in granularities
        }

    def store_kv_cache(
        self,
        granularity: int,
        kv_layers: List[Tuple[torch.Tensor, torch.Tensor]],
        repr_vector: torch.Tensor,
        token_indices: torch.Tensor,
        compression_info: dict
    ):
        """
        存储压缩后的KV-Cache

        Args:
            granularity: 粒度大小
            kv_layers: List[(k, v)] 所有层的压缩后KV
            repr_vector: (hidden_dim,) 代表向量
            token_indices: (n_kept,) 保留的token位置索引
            compression_info: 压缩统计信息
        """
        # 移到CPU节省GPU内存
        kv_layers_cpu = [(k.detach().cpu(), v.detach().cpu()) for k, v in kv_layers]
        repr_cpu = repr_vector.detach().cpu()
        indices_cpu = token_indices.detach().cpu()

        self.kv_stores[granularity]['keys'].append(kv_layers_cpu)
        self.kv_stores[granularity]['repr_vectors'].append(repr_cpu)
        self.kv_stores[granularity]['token_indices'].append(indices_cpu)
        self.kv_stores[granularity]['compression_stats'].append(compression_info)

    def retrieve_kv_cache(
        self,
        granularity: int,
        query_vector: torch.Tensor,
        topk: int
    ) -> List[List[Tuple[torch.Tensor, torch.Tensor]]]:
        """
        从指定粒度检索最相关的KV-Cache

        Args:
            granularity: 粒度
            query_vector: (hidden_dim,) 查询向量
            topk: 检索数量

        Returns:
            selected_kv_layers: List[List[(k, v)]] 检索到的KV列表
        """
        store = self.kv_stores[granularity]
        if len(store['repr_vectors']) == 0:
            return []

        # 计算相似度
        repr_vectors = torch.stack(store['repr_vectors']).to(self.device)
        query_vector_gpu = query_vector.to(self.device)
        similarities = torch.cosine_similarity(
            query_vector_gpu.unsqueeze(0), repr_vectors, dim=1
        )

        # TopK选择
        actual_topk = min(topk, len(similarities))
        top_indices = similarities.topk(actual_topk).indices.cpu().tolist()

        # 获取对应的KV-Cache并移回GPU
        selected_kv_layers = []
        for i in top_indices:
            kv_layers_cpu = store['keys'][i]
            kv_layers_gpu = [(k.to(self.device), v.to(self.device)) for k, v in kv_layers_cpu]
            selected_kv_layers.append(kv_layers_gpu)

        logger.debug(f"Granularity {granularity}: retrieved {len(selected_kv_layers)} blocks, "
                    f"max_sim={similarities.max().item():.3f}")

        return selected_kv_layers

    def get_stats(self):
        """获取存储统计信息"""
        stats = {}
        for gran in self.granularities:
            n_blocks = len(self.kv_stores[gran]['keys'])
            if n_blocks > 0:
                avg_tokens = np.mean([
                    len(indices) for indices in self.kv_stores[gran]['token_indices']
                ])
                avg_ratio = avg_tokens / gran if gran > 0 else 0
            else:
                avg_tokens = 0
                avg_ratio = 0

            stats[gran] = {
                'n_blocks': n_blocks,
                'avg_tokens_per_block': avg_tokens,
                'avg_keep_ratio': avg_ratio
            }
        return stats

class TokenSelector:
    def _select_tokens_with_dedup(
        self,
        full_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        importance_scores: torch.Tensor,
        target_k: int,
        similarity_threshold: float
    ) -> torch.Tensor:
        """
        思路3：去冗余选择tokens

        Args:
            full_kvs: 所有层的完整KV
            importance_scores: (seq_len,) token重要性
            target_k: 目标保留数量
            similarity_threshold: 相似度阈值

        Returns:
            final_indices: 最终保留的token索引
        """
        seq_len = importance_scores.shape[0]

        # 先选1.2倍候选（为去重留余地）
        candidate_k = min(int(target_k * 1.2), seq_len)
        candidate_indices = importance_scores.topk(candidate_k).indices

        # 🆕 确保类型和内存连续性
        candidate_indices = candidate_indices.long().contiguous()

        if not self.dedup_enabled or candidate_k <= target_k:
            return candidate_indices[:target_k].contiguous()

        # 提取最后一层的K向量
        last_layer_k = full_kvs[-1][0]  # (batch, n_heads, seq_len, dim)
        last_layer_k = last_layer_k.mean(dim=1).squeeze(0)  # (seq_len, dim)
        candidate_k_vectors = last_layer_k[candidate_indices]  # (candidate_k, dim)

        # 计算相似度矩阵（手动计算，避免torch.cosine_similarity的维度问题）
        # 归一化向量
        candidate_k_norm = candidate_k_vectors / candidate_k_vectors.norm(dim=1, keepdim=True)
        # 矩阵乘法得到余弦相似度
        sim_matrix = torch.mm(candidate_k_norm, candidate_k_norm.t())  # (candidate_k, candidate_k)

        # topk orders candidates by descending importance. Each surviving row
        # suppresses only later candidates, including ties, as in the greedy loop.
        # Transfer the comparison matrix once; scalar CUDA reads stall for every pair.
        redundant = (sim_matrix > similarity_threshold).cpu().numpy()
        keep = np.ones(candidate_k, dtype=bool)
        for i in range(candidate_k):
            if keep[i]:
                keep[i + 1:] &= ~redundant[i, i + 1:]
        kept_indices = candidate_indices[torch.from_numpy(keep).to(candidate_indices.device)]

        # 确保数量不超过target_k
        if len(kept_indices) > target_k:
            # 从kept中再选top-k（按importance）
            kept_importance = importance_scores[kept_indices]
            final_positions = kept_importance.topk(target_k).indices
            final_indices = kept_indices[final_positions]
        else:
            final_indices = kept_indices

        return final_indices
