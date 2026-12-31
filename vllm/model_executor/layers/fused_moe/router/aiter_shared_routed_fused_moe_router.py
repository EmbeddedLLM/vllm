# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.model_executor.layers.fused_moe.config import (
    RoutingMethodType,
    get_routing_method_type,
)
from vllm.model_executor.layers.fused_moe.router.base_router import (
    BaseRouter,
    mask_moe_padding,
    resolve_moe_padding,
)
from vllm.model_executor.layers.fused_moe.router.fused_topk_router import (
    dispatch_topk_softmax_func,
    fused_topk,
)


class AiterSharedRoutedFusedMoERouter(BaseRouter):
    """ROCm AITER router for models with fused shared experts.

    With a shared-expert gate (e.g. Qwen3-Next), the gate logits are appended
    to router_logits and each token's shared-expert weight is
    sigmoid(gate logit). When the AITER topk_softmax kernel supports sigmoid
    fusion, the routing softmax and shared-expert sigmoid are computed in a
    single kernel launch. Otherwise the shared-expert weights are injected into
    the pre-allocated AITER buffer via a fallback path.

    Without a shared-expert gate (e.g. DeepSeek-V2 style), router_logits only
    hold the routed experts and every token uses the shared experts with
    weight 1.0. The routed top-k is written directly into the pre-allocated
    AITER buffer, whose shared-expert slots are pre-filled.

    Only instantiated when rocm_aiter fused-MoE is active and
    num_fused_shared_experts > 0.

    masks_padding stays False: AITER writes shared/sentinel columns for every
    row, so a device row count masks only the routed prefix. Without a device
    count, the boolean fallback also masks only the routed prefix; shared and
    sentinel columns are never cleared because they are pre-filled once in
    `init_aiter_topK_meta_data` and reused across layers and steps. Padded rows
    therefore still dispatch shared-expert work; a known limitation until AITER
    masks shared-expert columns for padded rows.
    """

    def __init__(
        self,
        top_k: int,
        global_num_experts: int,
        num_fused_shared_experts: int,
        eplb_state: EplbLayerState | None = None,
        scoring_func: str = "softmax",
        renormalize: bool = True,
        has_shared_expert_gate: bool = False,
    ):
        super().__init__(
            top_k=top_k,
            global_num_experts=global_num_experts,
            eplb_state=eplb_state,
        )
        self.renormalize = renormalize
        self.scoring_func = scoring_func
        self.num_fused_shared_experts = num_fused_shared_experts
        self.has_shared_expert_gate = has_shared_expert_gate

    @property
    def routing_method_type(self) -> RoutingMethodType:
        return get_routing_method_type(
            scoring_func=self.scoring_func,
            top_k=self.top_k,
            renormalize=self.renormalize,
            num_expert_group=None,
            has_e_score_bias=False,
        )

    def _compute_routing(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        indices_type: torch.dtype | None,
        *,
        input_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert hidden_states.size(0) == router_logits.size(0), (
            "Number of tokens mismatch"
        )

        from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
            aiter_topK_meta_data,
        )

        M = hidden_states.size(0)
        topk = self.top_k
        num_fse = self.num_fused_shared_experts

        if not self.has_shared_expert_gate or rocm_aiter_ops.fuse_sigmoid_in_kernel(
            aiter_topK_meta_data
        ):
            assert aiter_topK_meta_data is not None, (
                "AITER topK meta data is not initialized. Ensure "
                "init_aiter_topK_meta_data is called before routing."
            )
            total_topk_weights, total_topk_ids = aiter_topK_meta_data
            assert total_topk_weights.shape[0] >= M, (
                f"AITER topK meta data supports {total_topk_weights.shape[0]} "
                f"tokens, but got {M} tokens."
            )
            total_topk_weights = total_topk_weights[:M]
            total_topk_ids = total_topk_ids[:M]
            topk_ids = total_topk_ids[:, :topk]

            # The kernel writes the routed slots in place. With a gate it also
            # writes sigmoid(gate logit) into the shared slots; without one the
            # pre-filled shared slots are left untouched.
            if self.has_shared_expert_gate:
                topk_weights = total_topk_weights
                shared_args = (num_fse, "sigmoid")
            else:
                topk_weights = total_topk_weights[:, :topk]
                shared_args = (0, "")
            topk_func = dispatch_topk_softmax_func(
                use_rocm_aiter=True,
                topk_weights=topk_weights,
                topk_indices=topk_ids,
                gating_output=router_logits,
                num_shared_experts=shared_args[0],
                shared_expert_scoring_func=shared_args[1],
            )
            token_expert_indices = torch.empty(
                M, topk, dtype=torch.int32, device=hidden_states.device
            )
            num_valid_rows, fallback_padding = resolve_moe_padding(M)
            topk_func(
                topk_weights,
                topk_ids,
                token_expert_indices,
                router_logits,
                self.renormalize,
                *shared_args,
                num_valid_rows=num_valid_rows,
            )
            if fallback_padding is not None:
                total_topk_weights, total_topk_ids = mask_moe_padding(
                    total_topk_weights,
                    total_topk_ids,
                    fallback_padding,
                    num_routed=topk,
                )
            return total_topk_weights, total_topk_ids

        routing_logits = router_logits[:, :-num_fse]
        shared_logits = router_logits[:, -num_fse:]

        topk_weights, topk_ids, _ = fused_topk(
            hidden_states=hidden_states,
            gating_output=routing_logits,
            topk=topk,
            renormalize=self.renormalize,
            indices_type=indices_type,
            scoring_func="softmax",
        )

        if aiter_topK_meta_data is not None:
            from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
                inject_shared_expert_weights,
            )

            shared_weights = torch.sigmoid(shared_logits)
            topk_weights, topk_ids = inject_shared_expert_weights(
                topk_weights,
                topk_ids,
                topk=topk,
                num_fused_shared_experts=num_fse,
                shared_expert_weights=shared_weights,
            )

        return topk_weights, topk_ids
