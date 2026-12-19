"""Linear-chain CRF inference over BIO tags, for one head or several at once."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn

from .bio import bio_constraint_masks, normalize_id2label

INITIAL_SCORE_RANGE = 0.1
EXCLUDED_SCORE = -1e4


class ConstrainedChain(nn.Module):
    """
    Start, transition and end scores per head, and every computation over them.

    Inputs are packed chains (`pack_chains`): emissions `[batch, width, heads, tags]`
    and a mask `[batch, width, heads]` padded on the right. Each head is its own chain
    with its own scores; the BIO constraints are the same for all of them, derived from
    `id2label` — starting on `I-X`, `O → I-X` and `I-X` after another type are
    excluded as `-inf` when the potentials are built, so no path through them has any
    weight, in the loss, Viterbi and the marginals alike (D155). With
    `constrain_transitions=False` every transition is allowed.

    The constraint masks are buffers that are not saved: they follow from `id2label`,
    so `reset_parameters` rebuilds them whenever a loaded model is materialised. Scores
    start uniform in ±0.1, as `pytorch-crf` started them. Everything is computed in float32 with autocast off, whatever the
    emissions' dtype.
    """

    def __init__(
        self,
        id2label: dict,
        num_heads: int = 1,
        constrain_transitions: bool = True,
    ) -> None:
        super().__init__()

        self.id2label = normalize_id2label(id2label)
        self.num_heads = num_heads
        self.num_tags = len(self.id2label)
        self.constrain_transitions = constrain_transitions

        invalid_start, invalid_transitions = self._constraint_masks()

        self.register_buffer("invalid_start", torch.tensor(invalid_start), persistent=False)
        self.register_buffer(
            "invalid_transitions", torch.tensor(invalid_transitions), persistent=False
        )

        self.start_transitions = nn.Parameter(_initial_scores(num_heads, self.num_tags))
        self.transitions = nn.Parameter(_initial_scores(num_heads, self.num_tags, self.num_tags))
        self.end_transitions = nn.Parameter(_initial_scores(num_heads, self.num_tags))

    def reset_parameters(self) -> None:
        """
        Draw the scores uniform in ±0.1 again, and rebuild the constraint masks.

        transformers calls it through the model's weight initialisation, which skips
        scores that were loaded from a checkpoint; the masks, never saved, are always
        rebuilt.
        """
        invalid_start, invalid_transitions = self._constraint_masks()
        device = self.invalid_start.device

        self.invalid_start.copy_(torch.tensor(invalid_start, device=device))
        self.invalid_transitions.copy_(torch.tensor(invalid_transitions, device=device))

        for scores in (self.start_transitions, self.transitions, self.end_transitions):
            nn.init.uniform_(scores, -INITIAL_SCORE_RANGE, INITIAL_SCORE_RANGE)

    def loss(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        The negative log-likelihood of the gold tags, per labelled word, balanced over heads.

        Each head's chains' negative log-likelihoods are summed over the batch and divided
        by that head's labelled words, then averaged over the heads with at least one
        (D158) — the rule `head_balanced_loss` applies to cross-entropy. A batch with no
        labelled word gives a zero that still carries a gradient.
        """
        with torch.autocast(device_type=emissions.device.type, enabled=False):
            emissions = emissions.float()
            nll = self.log_partition(emissions, mask) - self.path_score(emissions, tags, mask)

        words = mask.sum(dim=(0, 1))
        head_losses = nll.sum(dim=0) / words.clamp_min(1)
        loss = head_losses.sum() / (words > 0).sum().clamp_min(1)

        return loss + emissions.sum() * 0.0

    def log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Each chain's log total weight over every allowed tag path, `[batch, heads]`.

        An empty chain's is zero, the weight of its one empty path.
        """
        with torch.autocast(device_type=emissions.device.type, enabled=False):
            if emissions.shape[1] == 0:
                return emissions.new_zeros(emissions.shape[0], self.num_heads, dtype=torch.float32)

            start, transitions, end = self._potentials(EXCLUDED_SCORE)
            alphas = _forward_scores(
                emissions.float(), mask, start, transitions, EXCLUDED_SCORE, _log_matmul
            )
            log_partition = torch.logsumexp(alphas[:, -1] + end, dim=-1)

        return torch.where(mask.any(dim=1), log_partition, torch.zeros_like(log_partition))

    def path_score(
        self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """
        Each chain's score for the tag path `tags`, `[batch, heads]`; an empty chain's is zero.

        A path the constraints exclude raises: it has no weight, so its loss would be
        infinite. Rows encoded by this library never hold one (D157), so it means the
        rows' labels were built some other way.
        """
        self._check_tags(tags, mask)

        with torch.autocast(device_type=emissions.device.type, enabled=False):
            emissions = emissions.float()
            heads = torch.arange(self.num_heads, device=tags.device)
            lengths = mask.sum(dim=1)
            has_words = lengths > 0

            emission_scores = emissions.gather(-1, tags.unsqueeze(-1)).squeeze(-1)
            score = torch.where(mask, emission_scores, 0.0).sum(dim=1)

            if tags.shape[1] == 0:
                return score

            start = self.start_transitions[heads[None, :], tags[:, 0]]
            score = score + torch.where(has_words, start, 0.0)

            transitions = self.transitions[heads[None, None, :], tags[:, :-1], tags[:, 1:]]
            score = score + torch.where(mask[:, 1:], transitions, 0.0).sum(dim=1)

            last_tags = tags.gather(1, (lengths - 1).clamp_min(0).unsqueeze(1)).squeeze(1)
            end = self.end_transitions[heads[None, :], last_tags]

        return score + torch.where(has_words, end, 0.0)

    def viterbi(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Each chain's best allowed tag path, `[batch, width, heads]`, `-100` past its end.

        The best scores are prefix products in the `(max, +)` semiring, every step's
        backpointers are taken from them at once, and the path is read back by composing
        the backpointers: `ceil(log2(width))` parallel steps each way. The sums are grouped
        differently from a step-by-step recursion, so where two paths tie to float32
        rounding either may come back.
        """
        with torch.autocast(device_type=emissions.device.type, enabled=False):
            emissions = emissions.float()
            tags = torch.full(mask.shape, -100, dtype=torch.long, device=emissions.device)

            if emissions.shape[1] == 0:
                return tags

            start, transitions, end = self._potentials(-torch.inf)
            scores = _forward_scores(emissions, mask, start, transitions, -torch.inf, _max_matmul)
            backpointers = (scores[:, :-1, :, :, None] + transitions).argmax(dim=-2)
            last = (scores[:, -1] + end).argmax(dim=-1)

        return torch.where(mask, _backtrack(backpointers, mask, last), tags)

    def log_marginals(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Each step's log-probability of each tag given the whole chain, by forward-backward.

        `[batch, width, heads, tags]`, in float32. A tag the constraints rule out at a
        step is `-inf`; a step past a chain's end is zero throughout, a finite filler no
        reader uses (D161).
        """
        with torch.autocast(device_type=emissions.device.type, enabled=False):
            emissions = emissions.float()

            if emissions.shape[1] == 0:
                return torch.zeros_like(emissions)

            start, transitions, end = self._potentials(-torch.inf)
            alphas = _forward_scores(emissions, mask, start, transitions, -torch.inf, _log_matmul)
            betas = _backward_scores(emissions, mask, transitions, end, -torch.inf)
            log_partition = torch.logsumexp(alphas[:, -1] + end, dim=-1)
            marginals = alphas + betas - log_partition[:, None, :, None]

        return torch.where(mask[..., None], marginals, 0.0)

    def _constraint_masks(self) -> tuple[list[bool], list[list[bool]]]:
        if self.constrain_transitions:
            return bio_constraint_masks(self.id2label)

        return [False] * self.num_tags, [[False] * self.num_tags for _ in range(self.num_tags)]

    def _potentials(self, excluded: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Start, transition and end scores, the excluded ones set to `excluded`.

        `-inf` gives them no weight at all; the loss takes `EXCLUDED_SCORE`, whose weight
        is zero in float32 too, so that no gradient is taken through `logsumexp` of `-inf`
        alone, which is NaN.
        """
        start = self.start_transitions.float().masked_fill(self.invalid_start, excluded)
        transitions = self.transitions.float().masked_fill(self.invalid_transitions, excluded)

        return start, transitions, self.end_transitions.float()

    def _check_tags(self, tags: torch.Tensor, mask: torch.Tensor) -> None:
        unknown = mask & ((tags < 0) | (tags >= self.num_tags))

        if unknown.any():
            raise ValueError(
                f"Gold tags outside 0..{self.num_tags - 1} at [row, step, head] "
                f"{unknown.nonzero()[:10].tolist()}; the labels do not match this model's "
                "label2id."
            )

        if tags.shape[1] == 0:
            return

        excluded = torch.zeros_like(mask)
        excluded[:, 0] = mask[:, 0] & self.invalid_start[tags[:, 0]]
        excluded[:, 1:] = mask[:, 1:] & self.invalid_transitions[tags[:, :-1], tags[:, 1:]]

        if excluded.any():
            raise ValueError(
                f"Gold tag paths the BIO constraints exclude, at [row, step, head] "
                f"{excluded.nonzero()[:10].tolist()}: an I- with no B- or I- of its type "
                "before it. The library's encoder never produces one (D157); encode the "
                "rows with it, or pass constrain_transitions=False."
            )


def _initial_scores(*shape: int) -> torch.Tensor:
    return torch.empty(*shape).uniform_(-INITIAL_SCORE_RANGE, INITIAL_SCORE_RANGE)


def _forward_scores(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    start: torch.Tensor,
    transitions: torch.Tensor,
    excluded: float,
    matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """
    Each step's score of the paths ending in each tag, `[batch, width, heads, tags]`.

    The log total weight with `_log_matmul`, the best path's score with `_max_matmul`. A
    step past a chain's end repeats the last one. The recursion is a product of one matrix
    per step in the semiring, so it runs as a prefix scan; the start scores are the first
    matrix, every row the same.
    """
    batch_size, _, num_heads, num_tags = emissions.shape
    first = (start + emissions[:, 0])[:, None, :, None, :]
    first = first.expand(batch_size, 1, num_heads, num_tags, num_tags)
    steps = _step_matrices(emissions, mask, transitions, excluded)

    return _prefix_products(torch.cat([first, steps], dim=1), matmul)[..., 0, :]


def _backward_scores(
    emissions: torch.Tensor,
    mask: torch.Tensor,
    transitions: torch.Tensor,
    end: torch.Tensor,
    excluded: float,
) -> torch.Tensor:
    """
    Each step's log total weight of the continuations from each tag, `[batch, width, heads, tags]`.

    The suffix products of `_forward_scores`' matrices, the end scores appended, are the
    transposed prefix products of the transposed matrices in reverse order.
    """
    batch_size, _, num_heads, num_tags = emissions.shape
    last = end[None, None, :, None, :].expand(batch_size, 1, num_heads, num_tags, num_tags)
    steps = _step_matrices(emissions, mask, transitions, excluded).transpose(-1, -2).flip(1)

    return _prefix_products(torch.cat([last, steps], dim=1), _log_matmul).flip(1)[..., 0, :]


def _step_matrices(
    emissions: torch.Tensor, mask: torch.Tensor, transitions: torch.Tensor, excluded: float
) -> torch.Tensor:
    """Each step's transition and emission scores, `[batch, width - 1, heads, tags, tags]`; past
    a chain's end the semiring's identity, `excluded` off the diagonal."""
    num_tags = emissions.shape[-1]
    steps = transitions + emissions[:, 1:, :, None, :]
    identity = torch.full((num_tags, num_tags), excluded, device=emissions.device)

    return torch.where(mask[:, 1:, :, None, None], steps, identity.fill_diagonal_(0.0))


def _prefix_products(
    matrices: torch.Tensor, matmul: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
) -> torch.Tensor:
    """Inclusive prefix products along dimension 1 under `matmul`, in `ceil(log2(width))`
    parallel steps (Hillis and Steele)."""
    offset = 1

    while offset < matrices.shape[1]:
        products = matmul(matrices[:, :-offset], matrices[:, offset:])
        matrices = torch.cat([matrices[:, :offset], products], dim=1)
        offset *= 2

    return matrices


def _log_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return torch.logsumexp(left[..., :, :, None] + right[..., None, :, :], dim=-2)


def _max_matmul(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left[..., :, :, None] + right[..., None, :, :]).amax(dim=-2)


def _backtrack(backpointers: torch.Tensor, mask: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
    """
    Every step's tag on the best path, `[batch, width, heads]`, from the last step's.

    Step `t`'s backpointers map its tag to step `t - 1`'s, the identity past a chain's end;
    composing them from the end by pointer jumping gives all steps' maps at once.
    """
    batch_size, _, num_heads, num_tags = backpointers.shape
    identity = torch.arange(num_tags, device=backpointers.device).expand(
        batch_size, 1, num_heads, num_tags
    )
    maps = torch.where(mask[:, 1:, :, None], backpointers, identity)
    maps = torch.cat([maps, identity], dim=1).flip(1)
    offset = 1

    while offset < maps.shape[1]:
        composed = maps[:, offset:].gather(-1, maps[:, :-offset])
        maps = torch.cat([maps[:, :offset], composed], dim=1)
        offset *= 2

    last = last[:, None, :, None].expand(batch_size, maps.shape[1], num_heads, 1)

    return maps.flip(1).gather(-1, last)[..., 0]
