# coding: utf-8

"""MAGNET implemented on the SOIL/MMRec-compatible execution stack.

The framework supplies the standard x_label split, negative sampler and full-sort
evaluator.  This module only implements the model specified by the final TOIS manuscript.
"""

import json
import math
import os
from collections import OrderedDict

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

from common.abstract_recommender import GeneralRecommender


TEMPLATE_NAMES = [
    "B_Dom", "B_Bal", "B_Com",
    "A_Dom", "A_Bal", "A_Com",
    "S_Dom", "S_Bal", "S_Com",
]

DEFAULT_TEMPLATES = OrderedDict([
    ("B_Dom", [0.800, 0.100, 0.100]),
    ("B_Bal", [0.3666666667, 0.3166666667, 0.3166666667]),
    ("B_Com", [0.100, 0.450, 0.450]),
    ("A_Dom", [0.100, 0.800, 0.100]),
    ("A_Bal", [0.3166666667, 0.3666666667, 0.3166666667]),
    ("A_Com", [0.450, 0.100, 0.450]),
    ("S_Dom", [0.100, 0.100, 0.800]),
    ("S_Bal", [0.3166666667, 0.3166666667, 0.3666666667]),
    ("S_Com", [0.450, 0.450, 0.100]),
])

METRIC_MLP_HEADS = {
    "metric_expert",
    "raw_metric_expert",
    "anchored_metric",
    "metric_vector",
}


def _as_bool(value):
    if isinstance(value, bool):
        return value
    return str(value).lower() in {"1", "true", "yes", "y"}


def _source_calibrate(value):
    """Equation (6): divide by L2 norm plus the fixed 1e-8 stabilizer."""
    denominator = torch.linalg.vector_norm(
        value, ord=2, dim=-1, keepdim=True) + 1.0e-8
    return value / denominator


class TripletExpert(nn.Module):
    def __init__(self, template_w, dim=64, mode="fixed", dropout=0.1,
                 head="scalar_mlp", metric_score_scale=5.0,
                 anchor_content_scale=1.0, template_adapt_strength=1.0):
        super().__init__()
        self.mode = mode
        self.head = head
        template = torch.tensor(template_w, dtype=torch.float32)
        if mode == "homogeneous":
            template = torch.full_like(template, 1.0 / 3.0)
        self.register_buffer("template", template)
        self.register_buffer(
            "template_adapt_strength",
            torch.tensor(float(template_adapt_strength)))
        if mode == "learnable":
            self.logit = nn.Parameter(torch.log(template.clamp_min(1e-8)))
        elif mode in {"fixed", "homogeneous"}:
            self.register_buffer("fixed_w", template.clone())
        else:
            raise ValueError("unknown expert mode: {}".format(mode))

        in_dim = dim if head in {"hadamard_mlp", "behavior_plus_hadamard"} else 2 * dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, 1),
        )
        # Metric heads use an additional residual metric transform. Register it
        # only for those heads so the default scalar_mlp paper configuration
        # has no trainable tensors that are absent from its forward path.
        if head in METRIC_MLP_HEADS:
            self.metric_mlp = nn.Sequential(
                nn.Linear(dim, dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(dim, dim),
            )
            nn.init.zeros_(self.metric_mlp[-1].weight)
            nn.init.zeros_(self.metric_mlp[-1].bias)
        if head == "diag_expert":
            self.metric_diag = nn.Parameter(torch.ones(dim))
        # Keep all expert scores on the same fixed scale. Per-expert trainable
        # temperatures would create a hidden routing preference.
        self.register_buffer("metric_score_scale", torch.tensor(float(metric_score_scale)))
        self.register_buffer("anchor_content_scale", torch.tensor(float(anchor_content_scale)))
        if head == "dot_residual":
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if head in {"behavior_plus_scalar", "behavior_plus_hadamard"}:
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if head == "behavior_plus_dot":
            self.residual_logit = nn.Parameter(torch.tensor(-2.1972246))

    def get_weights(self):
        if self.mode == "learnable":
            learned = F.softmax(self.logit, dim=-1)
            rho = self.template_adapt_strength
            return (1.0 - rho) * self.template + rho * learned
        if self.mode in {"fixed", "homogeneous"}:
            return self.fixed_w
        raise RuntimeError("expert mode has no mixture weights: {}".format(self.mode))

    def make_input(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
        w = self.get_weights()
        x_u = w[0] * z_u + w[1] * h_a_u + w[2] * h_s_u
        x_i = w[0] * z_i + w[1] * h_a_i + w[2] * h_s_i
        return torch.cat([x_u, x_i], dim=-1)

    def forward(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
        behavior_dot = (z_u * z_i).sum(dim=-1)
        if self.head == "behavior_dot":
            return behavior_dot
        if self.head == "soil_fusion_dot":
            soil_u = z_u + h_a_u + h_s_u
            soil_i = z_i + h_a_i + h_s_i
            return (soil_u * soil_i).sum(dim=-1)
        if self.head == "scalar_mlp":
            return self.mlp(self.make_input(z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i)).squeeze(-1)
        w = self.get_weights()
        x_u = w[0] * z_u + w[1] * h_a_u + w[2] * h_s_u
        x_i = w[0] * z_i + w[1] * h_a_i + w[2] * h_s_i
        dot = (x_u * x_i).sum(dim=-1)
        if self.head == "dot":
            return dot
        if self.head == "dot_residual":
            return dot + self.mlp(torch.cat([x_u, x_i], dim=-1)).squeeze(-1)
        if self.head == "hadamard_mlp":
            return self.mlp(x_u * x_i).squeeze(-1)
        if self.head == "behavior_plus_scalar":
            return behavior_dot + self.mlp(torch.cat([x_u, x_i], dim=-1)).squeeze(-1)
        if self.head == "behavior_plus_hadamard":
            return behavior_dot + self.mlp(x_u * x_i).squeeze(-1)
        if self.head == "behavior_plus_dot":
            return behavior_dot + torch.sigmoid(self.residual_logit) * dot
        if self.head == "metric_expert":
            g_u = F.normalize(x_u + self.metric_mlp(x_u), dim=-1)
            g_i = F.normalize(x_i + self.metric_mlp(x_i), dim=-1)
            return self.metric_score_scale * (g_u * g_i).sum(dim=-1)
        if self.head == "raw_metric_expert":
            g_u = x_u + self.metric_mlp(x_u)
            g_i = x_i + self.metric_mlp(x_i)
            return (g_u * g_i).sum(dim=-1)
        if self.head == "diag_expert":
            return (x_u * x_i * self.metric_diag).sum(dim=-1)
        if self.head in {"anchored_dot", "anchored_metric", "anchored_cosine"}:
            anchored_u = z_u + self.anchor_content_scale * (
                w[1] * h_a_u + w[2] * h_s_u)
            anchored_i = z_i + self.anchor_content_scale * (
                w[1] * h_a_i + w[2] * h_s_i)
            if self.head == "anchored_cosine":
                return self.metric_score_scale * F.cosine_similarity(
                    anchored_u, anchored_i, dim=-1)
            if self.head == "anchored_metric":
                anchored_u = anchored_u + self.metric_mlp(anchored_u)
                anchored_i = anchored_i + self.metric_mlp(anchored_i)
            return (anchored_u * anchored_i).sum(dim=-1)
        if self.head == "metric_vector":
            g_u = F.normalize(x_u + self.metric_mlp(x_u), dim=-1)
            g_i = F.normalize(x_i + self.metric_mlp(x_i), dim=-1)
            return g_u * g_i
        if self.head == "evidence_score":
            evidence = torch.stack([
                F.cosine_similarity(z_u, z_i, dim=-1),
                F.cosine_similarity(h_a_u, h_a_i, dim=-1),
                F.cosine_similarity(h_s_u, h_s_i, dim=-1),
            ], dim=-1)
            return self.metric_score_scale * (evidence * w).sum(dim=-1)
        if self.head == "cosine_mix":
            return self.metric_score_scale * F.cosine_similarity(x_u, x_i, dim=-1)
        raise ValueError("unknown expert head: {}".format(self.head))

    def kl_to_template(self):
        if self.mode != "learnable":
            return self.template.new_zeros(())
        w = self.get_weights().clamp_min(1e-8)
        t = self.template.clamp_min(1e-8)
        return (w * (w.log() - t.log())).sum()


class Router(nn.Module):
    def __init__(self, dim=64, num_experts=9, top_k=4, use_modality=True):
        super().__init__()
        self.top_k = top_k
        self.use_modality = use_modality
        # Keep the router architecture fixed for the behavior-only control.
        # That control masks the four modality slots instead of shrinking the
        # gate, so its architecture and parameter count match the default.
        self.gate = nn.Linear(6 * dim, num_experts)
        # Near-uniform dense probabilities at initialization avoid a false MI
        # trigger, while tiny random weights still diversify the Top-K sets.
        nn.init.normal_(self.gate.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.gate.bias)

    def forward(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
        # Equation (13) uses component-wise router normalization.  This is
        # semantically distinct from Equation (6) source calibration, even
        # though both are L2-based operations.
        components = [z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i]
        components = [F.normalize(value, dim=-1, eps=1.0e-8)
                      for value in components]
        z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i = components
        if not self.use_modality:
            h_a_u = torch.zeros_like(h_a_u)
            h_a_i = torch.zeros_like(h_a_i)
            h_s_u = torch.zeros_like(h_s_u)
            h_s_i = torch.zeros_like(h_s_i)
        q = torch.cat([z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i], dim=-1)
        pi = F.softmax(self.gate(q), dim=-1)
        vals, idx = torch.topk(pi, self.top_k, dim=-1)
        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return pi, idx, vals


class MAGNET(GeneralRecommender):
    def __init__(self, config, dataloader):
        super().__init__(config, dataloader)
        self.embedding_dim = int(config["embedding_size"])
        self.n_ui_layers = int(config["n_ui_layers"])
        self.view_mode = str(config["view_mode"] or "sv").lower()
        self.aug_graph_source = str(config["aug_graph_source"] or "magnet").lower()
        configured_aug_weight = config["aug_view_weight"]
        self.aug_view_weight = 0.5 if configured_aug_weight is None else float(configured_aug_weight)
        if not 0.0 <= self.aug_view_weight <= 1.0:
            raise ValueError("aug_view_weight must be in [0, 1]")
        self.num_experts = int(config["num_experts"])
        self.top_k = int(config["router_top_k"])
        if not 1 <= self.top_k <= self.num_experts:
            raise ValueError("router_top_k must be in [1, num_experts]")
        self.lambda_routing = float(config["lambda_routing"])
        configured_coverage = config["lambda_coverage"]
        configured_confidence = config["lambda_confidence"]
        self.lambda_coverage = (
            6.0 * self.lambda_routing if configured_coverage is None
            else float(configured_coverage))
        self.lambda_confidence = (
            self.lambda_routing if configured_confidence is None
            else float(configured_confidence))
        self.lambda_stage2_coverage = float(
            2.0 * self.lambda_routing if config["lambda_stage2_coverage"] is None
            else config["lambda_stage2_coverage"])
        self.stage2_objective = str(
            config["stage2_objective"] or "legacy").lower()
        if self.stage2_objective not in {"legacy", "mi", "population", "instance"}:
            raise ValueError("unknown stage2_objective")
        self.lambda_stage2_mi = float(
            6.0 * self.lambda_routing if config["lambda_stage2_mi"] is None
            else config["lambda_stage2_mi"])
        if self.lambda_stage2_mi < 0.0:
            raise ValueError("lambda_stage2_mi must be non-negative")
        self.lambda_exploration = float(
            self.lambda_routing if config["lambda_exploration"] is None
            else config["lambda_exploration"])
        self.l2_coefficient = float(config["weight_decay"] or 0.0)
        self.explicit_l2_regularization = True
        self.routing_schedule = str(config["routing_schedule"] or "entropy")
        if self.routing_schedule not in {"entropy", "fixed_midpoint", "coverage_only", "instance_only", "single_stage"}:
            raise ValueError("unknown routing_schedule")
        configured_exploration_fraction = config["exploration_fraction"]
        self.exploration_fraction = float(
            0.05 if configured_exploration_fraction is None
            else configured_exploration_fraction)
        if not 0.0 <= self.exploration_fraction <= 1.0:
            raise ValueError("exploration_fraction must be in [0, 1]")
        self.max_optimization_updates = int(config["epochs"]) * len(dataloader)
        if self.max_optimization_updates <= 0:
            raise ValueError("max_optimization_updates must be positive")
        self.exploration_updates = int(math.floor(
            self.exploration_fraction * self.max_optimization_updates))
        self.stage2_blend_epochs = int(config["stage2_blend_epochs"] or 0)
        self.stage2_router_lr_scale = float(
            config["stage2_router_lr_scale"]
            if config["stage2_router_lr_scale"] is not None else 1.0)
        if not 0.0 <= self.stage2_router_lr_scale <= 1.0:
            raise ValueError("stage2_router_lr_scale must be in [0, 1]")
        self.stage2_sparse_mode = str(
            config["stage2_sparse_mode"] or "renorm").lower()
        if self.stage2_sparse_mode not in {"renorm", "mass_preserving"}:
            raise ValueError("unknown stage2_sparse_mode")
        self.template_freeze_epochs = int(config["template_freeze_epochs"] or 0)
        self.template_lr_scale = float(config["template_lr_scale"] or 1.0)
        self.template_adapt_strength = float(
            config["template_adapt_strength"]
            if config["template_adapt_strength"] is not None else 1.0)
        if not 0.0 <= self.template_adapt_strength <= 1.0:
            raise ValueError("template_adapt_strength must be in [0, 1]")
        self.lambda_anchor = float(config["lambda_anchor"] or 0.0)
        self.lambda_view_contrast = float(config["lambda_view_contrast"] or 0.0)
        self.lambda_soil_cl1 = float(config["lambda_soil_cl1"] or 0.0)
        self.lambda_soil_cl2 = float(config["lambda_soil_cl2"] or 0.0)
        self.view_contrast_temperature = float(
            config["view_contrast_temperature"] or 0.5)
        self.entropy_threshold = float(config["entropy_threshold"])
        self.trigger_window = int(config["trigger_window"])
        if self.trigger_window <= 0:
            raise ValueError("trigger_window must be positive")
        self.dense_stage1_forward = _as_bool(config["dense_stage1_forward"])
        self.dense_stage2_forward = _as_bool(config["dense_stage2_forward"])
        self.eval_item_chunk_size = int(config["eval_item_chunk_size"])
        self.probe_grad_ratio = _as_bool(config["probe_grad_ratio"])
        self.config_id = str(config["config_id"])
        self.cue_normalization = str(config["cue_normalization"] or "none").lower()
        self.cue_encoder = str(config["cue_encoder"] or "linear").lower()
        self.cue_graph_layers = int(config["cue_graph_layers"] or 1)
        self.cue_user_pool = str(config["cue_user_pool"] or "mean").lower()
        self.expert_head = str(config["expert_head"] or "scalar_mlp").lower()
        self.metric_score_scale = float(config["metric_score_scale"] or 5.0)
        self.anchor_content_scale = float(config["anchor_content_scale"] or 1.0)
        self.knn_a = int(config["knn_a"])
        self.knn_i = int(config["knn_i"])
        self.knn_k = int(config["knn_k"] or 10)
        self.magnet_graph_k = int(config["magnet_graph_k"] or 20)
        self.magnet_graph_r = int(config["magnet_graph_r"] or 200)
        self.magnet_aug_graph_file = str(
            config["magnet_aug_graph_file"] or
            "magnet_aug_k{}_r{}.pt".format(
                self.magnet_graph_k, self.magnet_graph_r))

        interaction = dataloader.inter_matrix(form="coo").astype(np.float32)
        self.register_buffer("norm_adj", self._normalized_bipartite_adj(interaction))
        if self.view_mode in {"dv", "overlay"}:
            dataset_path = os.path.abspath(os.path.join(
                str(config["data_path"]), str(config["dataset"])))
            if self.aug_graph_source == "magnet":
                graph_path = os.path.join(dataset_path, self.magnet_aug_graph_file)
                payload = torch.load(graph_path, map_location="cpu", weights_only=False)
                metadata = payload.get("metadata", {})
                if metadata.get("split") != "x_label=0 only":
                    raise ValueError("augmented graph is not certified train-only")
                filtering = metadata.get("filtering", "top_r")
                expected_filtering = str(config["graph_filtering"] or "top_r")
                if filtering != expected_filtering:
                    raise ValueError("augmented graph filtering mismatch")
                expected_metadata = {
                    "k": self.magnet_graph_k,
                    "r": self.magnet_graph_r,
                    "n_users": self.n_users,
                    "n_items": self.n_items,
                }
                for key, expected in expected_metadata.items():
                    if int(metadata.get(key, -1)) != int(expected):
                        raise ValueError(
                            "augmented graph metadata mismatch for {}: {} != {}".format(
                                key, metadata.get(key), expected))
                augmented = payload["graph"].coalesce()
            elif self.aug_graph_source == "soil":
                graph_path = os.path.join(
                    dataset_path, "mm_attractive_{}.pt".format(self.knn_a))
                modality_graph = torch.load(
                    graph_path, map_location="cpu", weights_only=False).coalesce()
                augmented = (self.norm_adj + 0.5 * modality_graph).coalesce()
            else:
                raise ValueError("unknown aug_graph_source: {}".format(
                    self.aug_graph_source))
            expected_shape = (self.n_users + self.n_items, self.n_users + self.n_items)
            if tuple(augmented.shape) != expected_shape:
                raise ValueError("augmented graph shape mismatch")
            self.register_buffer("aug_norm_adj", augmented)
        elif self.view_mode != "sv":
            raise ValueError("unknown view mode: {}".format(self.view_mode))
        if self.cue_user_pool == "mean":
            user_pool = self._row_normalized_user_item(interaction)
        elif self.cue_user_pool == "symmetric":
            user_pool = self._symmetric_normalized_user_item(interaction)
        elif self.cue_user_pool == "soil":
            dataset_path = os.path.abspath(os.path.join(
                str(config["data_path"]), str(config["dataset"])))
            modality_user_graph = torch.load(
                os.path.join(
                    dataset_path,
                    "mm_attractive_{}_R.pt".format(self.knn_a)),
                map_location="cpu", weights_only=False).coalesce()
            user_pool = (
                self._symmetric_normalized_user_item(interaction) +
                0.5 * modality_user_graph).coalesce()
        else:
            raise ValueError("unknown cue_user_pool: {}".format(self.cue_user_pool))
        self.register_buffer("user_pool", user_pool)

        self.user_embedding = nn.Embedding(self.n_users, self.embedding_dim)
        self.item_embedding = nn.Embedding(self.n_items, self.embedding_dim)
        nn.init.xavier_uniform_(self.user_embedding.weight)
        nn.init.xavier_uniform_(self.item_embedding.weight)
        self.behavior_projection = nn.Linear(self.embedding_dim, self.embedding_dim)
        nn.init.eye_(self.behavior_projection.weight)
        nn.init.zeros_(self.behavior_projection.bias)
        self.image_projection = nn.Linear(self.v_feat.shape[1], self.embedding_dim)
        self.text_projection = nn.Linear(self.t_feat.shape[1], self.embedding_dim)
        self.input_feature_l2 = _as_bool(config["input_feature_l2"])
        if self.input_feature_l2:
            self.v_feat = F.normalize(self.v_feat, dim=-1)
            self.t_feat = F.normalize(self.t_feat, dim=-1)
        if self.cue_encoder in {"soil_graph", "linear_graph", "soil_full"}:
            dataset_path = os.path.abspath(os.path.join(
                str(config["data_path"]), str(config["dataset"])))
            image_graph_path = os.path.join(
                dataset_path,
                "image_interest_{}_{}.pt".format(self.knn_k, self.knn_i))
            text_graph_path = os.path.join(
                dataset_path,
                "text_interest_{}_{}.pt".format(self.knn_k, self.knn_i))
            if not os.path.exists(image_graph_path) or not os.path.exists(text_graph_path):
                raise FileNotFoundError(
                    "SOIL cue graphs are required: {}, {}".format(
                        image_graph_path, text_graph_path))
            image_graph = torch.load(image_graph_path, map_location="cpu", weights_only=False)
            text_graph = torch.load(text_graph_path, map_location="cpu", weights_only=False)
            self.register_buffer("image_cue_graph", image_graph.coalesce())
            self.register_buffer("text_cue_graph", text_graph.coalesce())
        elif self.cue_encoder != "linear":
            raise ValueError("unknown cue encoder: {}".format(self.cue_encoder))
        if self.cue_encoder == "soil_full":
            self.image_cue_gate = nn.Linear(self.embedding_dim, self.embedding_dim)
            self.text_cue_gate = nn.Linear(self.embedding_dim, self.embedding_dim)
            self.cue_attention = nn.Sequential(
                nn.Linear(self.embedding_dim, self.embedding_dim),
                nn.Tanh(),
                nn.Linear(self.embedding_dim, 1, bias=False),
            )

        bank = self._load_template_bank(config)
        mode = str(config["template_mode"])
        dropout = float(config["dropout"])
        self.experts = nn.ModuleList([
            TripletExpert(bank[name], self.embedding_dim, mode=mode, dropout=dropout,
                          head=self.expert_head, metric_score_scale=self.metric_score_scale,
                          anchor_content_scale=self.anchor_content_scale,
                          template_adapt_strength=self.template_adapt_strength)
            for name in TEMPLATE_NAMES
        ])
        for expert in self.experts:
            if expert.mode == "learnable" and self.template_lr_scale != 1.0:
                expert.logit.register_hook(
                    lambda grad, scale=self.template_lr_scale: grad * scale)
        if len(self.experts) != self.num_experts:
            raise ValueError("template bank/expert count mismatch: {} != {}".format(
                len(self.experts), self.num_experts))
        if self.expert_head == "metric_vector":
            self.pair_score_head = nn.Linear(self.embedding_dim, 1)
            nn.init.constant_(self.pair_score_head.weight, self.metric_score_scale)
            nn.init.zeros_(self.pair_score_head.bias)
        router_use_modality = _as_bool(config["router_use_modality"])
        self.router = Router(
            dim=self.embedding_dim,
            num_experts=self.num_experts,
            top_k=self.top_k,
            use_modality=router_use_modality,
        )
        # Stage 1 discovers the routing structure.  Once sparse specialization
        # starts, optionally slow only the router while experts keep learning.
        # The hook is dynamic because the stage transition happens mid-run.
        for parameter in self.router.parameters():
            parameter.register_hook(
                lambda grad: grad * (self.stage2_router_lr_scale
                                     if int(self.routing_stage.item()) == 2
                                     else 1.0))
        expected_router_dim = 6 * self.embedding_dim
        actual_router_dim = self.router.gate.in_features
        if actual_router_dim != expected_router_dim:
            raise RuntimeError("router dimension mismatch: {} != {}".format(
                actual_router_dim, expected_router_dim))
        print("MAGNET_ROUTER_AUDIT config_id={} input_dim={} modality_aware={}".format(
            self.config_id, actual_router_dim, router_use_modality), flush=True)

        self.register_buffer("routing_stage", torch.tensor(
            2 if self.routing_schedule in {"instance_only", "single_stage"} else 1,
            dtype=torch.long))
        self.register_buffer("global_step", torch.tensor(0, dtype=torch.long))
        self.register_buffer("stage2_start_step", torch.tensor(
            1 if self.routing_schedule in {"instance_only", "single_stage"} else -1, dtype=torch.long))
        self.register_buffer("routing_trigger_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("epochs_seen", torch.tensor(0, dtype=torch.long))
        self.register_buffer("initial_h_norm", torch.tensor(-1.0))
        self.register_buffer("initial_instance_h_norm", torch.tensor(-1.0))
        self.register_buffer("initial_mi_norm", torch.tensor(-1.0))
        self._pending_h_cov = None
        self._pending_diagnostics = None
        self._update_trace = []
        self.register_buffer("stage_positive_events", torch.zeros(2, dtype=torch.long))
        self.register_buffer("stage_selection_counts", torch.zeros((2, self.num_experts), dtype=torch.long))
        self._epoch_stats = self._new_epoch_stats()

    def _load_template_bank(self, config):
        bank_kind = str(config["template_bank"])
        if bank_kind == "default":
            bank = DEFAULT_TEMPLATES
        elif bank_kind == "uniform":
            bank = OrderedDict((name, [1.0 / 3] * 3) for name in TEMPLATE_NAMES)
        else:
            path = bank_kind
            if not os.path.isabs(path):
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                project_relative = os.path.join(project_root, path)
                path = project_relative if os.path.exists(project_relative) else os.path.abspath(path)
            with open(path, "r") as handle:
                payload = json.load(handle)
            raw = payload.get("templates", payload)
            bank = OrderedDict((name, raw[name]) for name in TEMPLATE_NAMES)
        temperature = float(config["template_init_temperature"] or 1.0)
        if temperature <= 0:
            raise ValueError("template_init_temperature must be positive")
        if temperature == 1.0:
            return bank
        softened = OrderedDict()
        for name, weights in bank.items():
            logits = np.log(np.asarray(weights, dtype=np.float64).clip(1.0e-12))
            values = np.exp(logits / temperature)
            softened[name] = (values / values.sum()).tolist()
        return softened

    @staticmethod
    def _to_sparse_tensor(matrix):
        matrix = matrix.tocoo().astype(np.float32)
        indices = torch.from_numpy(np.vstack([matrix.row, matrix.col]).astype(np.int64))
        values = torch.from_numpy(matrix.data)
        return torch.sparse_coo_tensor(indices, values, matrix.shape).coalesce()

    def _normalized_bipartite_adj(self, interaction):
        n_nodes = self.n_users + self.n_items
        rows = np.concatenate([interaction.row, self.n_users + interaction.col])
        cols = np.concatenate([self.n_users + interaction.col, interaction.row])
        values = np.ones(rows.shape[0], dtype=np.float32)
        adj = sp.coo_matrix((values, (rows, cols)), shape=(n_nodes, n_nodes))
        degree = np.asarray(adj.sum(axis=1)).reshape(-1)
        inv = np.zeros_like(degree, dtype=np.float32)
        mask = degree > 0
        inv[mask] = np.power(degree[mask], -0.5)
        norm = sp.diags(inv).dot(adj).dot(sp.diags(inv))
        return self._to_sparse_tensor(norm)

    def _row_normalized_user_item(self, interaction):
        degree = np.asarray(interaction.tocsr().sum(axis=1)).reshape(-1)
        inv = np.zeros_like(degree, dtype=np.float32)
        mask = degree > 0
        inv[mask] = 1.0 / degree[mask]
        return self._to_sparse_tensor(sp.diags(inv).dot(interaction))

    def _symmetric_normalized_user_item(self, interaction):
        csr = interaction.tocsr()
        user_degree = np.asarray(csr.sum(axis=1)).reshape(-1)
        item_degree = np.asarray(csr.sum(axis=0)).reshape(-1)
        user_inv = np.zeros_like(user_degree, dtype=np.float32)
        item_inv = np.zeros_like(item_degree, dtype=np.float32)
        user_mask = user_degree > 0
        item_mask = item_degree > 0
        user_inv[user_mask] = np.power(user_degree[user_mask], -0.5)
        item_inv[item_mask] = np.power(item_degree[item_mask], -0.5)
        normalized = sp.diags(user_inv).dot(csr).dot(sp.diags(item_inv))
        return self._to_sparse_tensor(normalized)

    def _new_epoch_stats(self):
        return {
            "steps": 0,
            "bpr": 0.0,
            "routing": 0.0,
            "mean_anchor_kl": 0.0,
            "view_contrast": 0.0,
            "ratio_loss": 0.0,
            "ratio_grad": 0.0,
            "ratio_grad_count": 0,
            "h_norm": 0.0,
            "instance_h_norm": 0.0,
            "mi_norm": 0.0,
            "blend_alpha": 0.0,
            "fallback_mass": 0.0,
            "usage": torch.zeros(self.num_experts, dtype=torch.float64),
            "routed_mass": torch.zeros(self.num_experts, dtype=torch.float64),
            "dense_mass": torch.zeros(self.num_experts, dtype=torch.float64),
        }

    def pre_epoch_processing(self):
        self._epoch_stats = self._new_epoch_stats()
        self._update_trace = []

    def post_epoch_processing(self):
        self.epochs_seen.add_(1)
        stats = self.epoch_diagnostics()
        return "MAGNET_DIAGNOSTICS " + json.dumps(stats, sort_keys=True)

    @torch.no_grad()
    def post_optimization_step(self):
        """Advance the PDF-defined step-level routing schedule.

        The just-completed optimization step uses the stage that was active at
        its start.  A fourth consecutive qualifying Stage-1 step records the
        transition, and Stage 2 becomes active for the next step.
        """
        if self._pending_h_cov is None:
            raise RuntimeError("missing routing statistic for optimization step")
        self.global_step.add_(1)
        stage_used = int(self.routing_stage.item())
        if self._pending_diagnostics is not None:
            self._update_trace.append(dict(
                self._pending_diagnostics, update=int(self.global_step.item()),
                stage=stage_used))
        if float(self._pending_h_cov) >= self.entropy_threshold:
            self.routing_trigger_count.add_(1)
        else:
            self.routing_trigger_count.zero_()
        switch = (
            self.routing_schedule == "entropy" and
            int(self.routing_trigger_count.item()) >= self.trigger_window
        ) or (
            self.routing_schedule == "fixed_midpoint" and
            int(self.global_step.item()) >= self.max_optimization_updates // 2
        )
        if stage_used == 1 and switch:
            self.routing_stage.fill_(2)
            self.stage2_start_step.fill_(int(self.global_step.item()) + 1)
        self._pending_diagnostics = None
        self._pending_h_cov = None

    def encode(self, return_views=False):
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        def propagate(adjacency):
            layers = [ego]
            current = ego
            for _ in range(self.n_ui_layers):
                current = torch.sparse.mm(adjacency, current)
                layers.append(current)
            return torch.stack(layers, dim=1).mean(dim=1)

        z_ui = propagate(self.aug_norm_adj if self.view_mode == "overlay" else self.norm_adj)
        z_uig = None
        z = z_ui
        if self.view_mode == "dv":
            z_uig = propagate(self.aug_norm_adj)
            z = ((1.0 - self.aug_view_weight) * z_ui +
                 self.aug_view_weight * z_uig)
        z_u, z_i = torch.split(z, [self.n_users, self.n_items], dim=0)
        if self.cue_encoder != "soil_full":
            z_u, z_i = self.behavior_projection(z_u), self.behavior_projection(z_i)

        v_input, t_input = self.v_feat, self.t_feat
        if self.cue_normalization == "input_l2":
            v_input, t_input = F.normalize(v_input, dim=-1), F.normalize(t_input, dim=-1)
        h_a_i = self.image_projection(v_input)
        h_s_i = self.text_projection(t_input)
        if self.cue_encoder == "soil_graph":
            # SOIL-style content gates place all three branches in the shared
            # ID space before modality-specific graph propagation.
            h_a_i = self.item_embedding.weight * torch.sigmoid(h_a_i)
            h_s_i = self.item_embedding.weight * torch.sigmoid(h_s_i)
        elif self.cue_encoder == "soil_full":
            h_a_i = self.item_embedding.weight * torch.sigmoid(
                self.image_cue_gate(h_a_i))
            h_s_i = self.item_embedding.weight * torch.sigmoid(
                self.text_cue_gate(h_s_i))
        if self.cue_encoder in {"soil_graph", "linear_graph", "soil_full"}:
            for _ in range(self.cue_graph_layers):
                h_a_i = torch.sparse.mm(self.image_cue_graph, h_a_i)
                h_s_i = torch.sparse.mm(self.text_cue_graph, h_s_i)
        # Equation (4): pool projected item cues over training histories before
        # applying the Equation (6) source calibration.
        h_a_u = torch.sparse.mm(self.user_pool, h_a_i)
        h_s_u = torch.sparse.mm(self.user_pool, h_s_i)
        if self.cue_encoder == "soil_full":
            image_nodes = torch.cat([h_a_u, h_a_i], dim=0)
            text_nodes = torch.cat([h_s_u, h_s_i], dim=0)
            attention_logits = torch.cat([
                self.cue_attention(image_nodes),
                self.cue_attention(text_nodes),
            ], dim=-1)
            common_weight = F.softmax(attention_logits, dim=-1)
            image_nodes = (
                (1.0 - common_weight[:, 0:1]) * image_nodes / 3.0)
            text_nodes = (
                (1.0 - common_weight[:, 1:2]) * text_nodes / 3.0)
            h_a_u, h_a_i = torch.split(
                image_nodes, [self.n_users, self.n_items], dim=0)
            h_s_u, h_s_i = torch.split(
                text_nodes, [self.n_users, self.n_items], dim=0)
        router_inputs = (z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i)
        if self.cue_normalization == "l2_all":
            calibrated = [z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i]
            calibrated = [_source_calibrate(value) for value in calibrated]
            z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i = calibrated
        elif self.cue_normalization == "layernorm_all":
            z_u = F.layer_norm(z_u, (self.embedding_dim,))
            z_i = F.layer_norm(z_i, (self.embedding_dim,))
            h_a_u = F.layer_norm(h_a_u, (self.embedding_dim,))
            h_a_i = F.layer_norm(h_a_i, (self.embedding_dim,))
            h_s_u = F.layer_norm(h_s_u, (self.embedding_dim,))
            h_s_i = F.layer_norm(h_s_i, (self.embedding_dim,))
        elif self.cue_normalization == "l2_content":
            content = [h_a_u, h_a_i, h_s_u, h_s_i]
            content = [_source_calibrate(value) for value in content]
            h_a_u, h_a_i, h_s_u, h_s_i = content
        elif self.cue_normalization not in {"none", "input_l2"}:
            raise ValueError("unknown cue normalization: {}".format(
                self.cue_normalization))
        outputs = (z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i)
        if return_views:
            return outputs, {"ui": z_ui, "uig": z_uig, "router_inputs": router_inputs}
        return outputs

    def _pair_scores(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i, collect_stats=False,
                     router_inputs=None):
        query = router_inputs if router_inputs is not None else (z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i)
        pi, selected, selected_weight = self.router(*query)
        if collect_stats:
            stage_index = int(self.routing_stage.item()) - 1
            with torch.no_grad():
                self.stage_positive_events[stage_index] += pi.shape[0]
                self.stage_selection_counts[stage_index] += torch.bincount(
                    selected.reshape(-1), minlength=self.num_experts)

        if self.expert_head == "soil_fusion_dot":
            fused_u = z_u + h_a_u + h_s_u
            fused_i = z_i + h_a_i + h_s_i
            scores = (fused_u * fused_i).sum(dim=-1)
            if collect_stats:
                usage = torch.bincount(
                    selected.reshape(-1), minlength=self.num_experts).double().cpu()
                self._epoch_stats["usage"] += usage
                routed_mass = pi.new_zeros(self.num_experts)
                routed_mass.scatter_add_(
                    0, selected.reshape(-1), selected_weight.reshape(-1))
                self._epoch_stats["routed_mass"] += routed_mass.detach().double().cpu()
                self._epoch_stats["dense_mass"] += pi.sum(dim=0).detach().double().cpu()
            return scores, pi
        if self.expert_head in {"representation_moe", "anchored_representation_moe"}:
            aggregate_u = z_u.new_zeros(z_u.shape)
            aggregate_i = z_i.new_zeros(z_i.shape)
            use_dense = (
                self.dense_stage1_forward and
                int(self.routing_stage.item()) == 1) or (
                self.dense_stage2_forward and
                int(self.routing_stage.item()) == 2)
            mass_preserving = (
                int(self.routing_stage.item()) == 2 and
                self.stage2_sparse_mode == "mass_preserving" and
                not use_dense)
            blend_alpha = 1.0
            blended_pi = None
            fallback_mass = pi.new_zeros(pi.shape[0])
            target_pi = None
            if int(self.routing_stage.item()) == 2 and not use_dense:
                target_pi = pi.new_zeros(pi.shape)
                if mass_preserving:
                    selected_target_weight = pi.gather(1, selected)
                    fallback_mass = 1.0 - selected_target_weight.sum(dim=-1)
                else:
                    selected_target_weight = selected_weight
                target_pi.scatter_(1, selected, selected_target_weight)
            if (target_pi is not None and self.stage2_blend_epochs > 0):
                stage2_age = max(
                    1, int(self.global_step.item()) + 1 -
                    int(self.stage2_start_step.item()) + 1)
                blend_alpha = min(
                    1.0, stage2_age / float(self.stage2_blend_epochs))
                if blend_alpha < 1.0:
                    blended_pi = ((1.0 - blend_alpha) * pi +
                                  blend_alpha * target_pi)
            if mass_preserving:
                shared_template = torch.stack([
                    expert.get_weights() for expert in self.experts
                ]).mean(dim=0)
                if self.expert_head == "representation_moe":
                    shared_u = self.anchor_content_scale * (
                        shared_template[0] * z_u +
                        shared_template[1] * h_a_u +
                        shared_template[2] * h_s_u)
                    shared_i = self.anchor_content_scale * (
                        shared_template[0] * z_i +
                        shared_template[1] * h_a_i +
                        shared_template[2] * h_s_i)
                else:
                    shared_u = z_u + self.anchor_content_scale * (
                        shared_template[1] * h_a_u +
                        shared_template[2] * h_s_u)
                    shared_i = z_i + self.anchor_content_scale * (
                        shared_template[1] * h_a_i +
                        shared_template[2] * h_s_i)
                aggregate_u.add_(blend_alpha * fallback_mass[:, None] * shared_u)
                aggregate_i.add_(blend_alpha * fallback_mass[:, None] * shared_i)
            for expert_id, expert in enumerate(self.experts):
                template = expert.get_weights()
                if template is None:
                    raise ValueError("representation_moe requires triplet experts")
                if (expert.mode == "learnable" and
                        int(self.epochs_seen.item()) < self.template_freeze_epochs):
                    template = template.detach()
                if use_dense or blended_pi is not None:
                    pair_idx = torch.arange(z_u.shape[0], device=z_u.device)
                    weight = (pi[:, expert_id] if use_dense else
                              blended_pi[:, expert_id])
                else:
                    pair_idx, slot_idx = torch.where(selected == expert_id)
                    if pair_idx.numel() == 0:
                        continue
                    weight = (target_pi[pair_idx, expert_id] if
                              target_pi is not None else
                              selected_weight[pair_idx, slot_idx])
                if self.expert_head == "representation_moe":
                    expert_u = expert.anchor_content_scale * (
                        template[0] * z_u[pair_idx] +
                        template[1] * h_a_u[pair_idx] +
                        template[2] * h_s_u[pair_idx])
                    expert_i = expert.anchor_content_scale * (
                        template[0] * z_i[pair_idx] +
                        template[1] * h_a_i[pair_idx] +
                        template[2] * h_s_i[pair_idx])
                else:
                    expert_u = z_u[pair_idx] + expert.anchor_content_scale * (
                        template[1] * h_a_u[pair_idx] +
                        template[2] * h_s_u[pair_idx])
                    expert_i = z_i[pair_idx] + expert.anchor_content_scale * (
                        template[1] * h_a_i[pair_idx] +
                        template[2] * h_s_i[pair_idx])
                aggregate_u.index_add_(0, pair_idx, weight[:, None] * expert_u)
                aggregate_i.index_add_(0, pair_idx, weight[:, None] * expert_i)
            scores = (aggregate_u * aggregate_i).sum(dim=-1)
            if collect_stats:
                usage = torch.bincount(
                    selected.reshape(-1), minlength=self.num_experts).double().cpu()
                self._epoch_stats["usage"] += usage
                routed_mass = pi.new_zeros(self.num_experts)
                routed_mass.scatter_add_(
                    0, selected.reshape(-1), selected_weight.reshape(-1))
                self._epoch_stats["routed_mass"] += routed_mass.detach().double().cpu()
                self._epoch_stats["dense_mass"] += pi.sum(dim=0).detach().double().cpu()
                self._epoch_stats["blend_alpha"] += blend_alpha
                self._epoch_stats["fallback_mass"] += fallback_mass.mean().item()
            return scores, pi
        if self.expert_head == "metric_vector":
            expert_aggregate = z_u.new_zeros((z_u.shape[0], self.embedding_dim))
        else:
            scores = z_u.new_zeros(z_u.shape[0])
        # Evaluate only pairs for which an expert is selected.
        for expert_id, expert in enumerate(self.experts):
            pair_idx, slot_idx = torch.where(selected == expert_id)
            if pair_idx.numel() == 0:
                continue
            expert_score = expert(
                z_u[pair_idx], z_i[pair_idx], h_a_u[pair_idx], h_a_i[pair_idx],
                h_s_u[pair_idx], h_s_i[pair_idx],
            )
            weight = selected_weight[pair_idx, slot_idx]
            if self.expert_head == "metric_vector":
                expert_aggregate.index_add_(0, pair_idx, weight[:, None] * expert_score)
            else:
                scores.index_add_(0, pair_idx, weight * expert_score)

        if self.expert_head == "metric_vector":
            scores = self.pair_score_head(expert_aggregate).squeeze(-1)

        if collect_stats:
            usage = torch.bincount(selected.reshape(-1), minlength=self.num_experts).double().cpu()
            self._epoch_stats["usage"] += usage
            routed_mass = pi.new_zeros(self.num_experts)
            routed_mass.scatter_add_(0, selected.reshape(-1), selected_weight.reshape(-1))
            self._epoch_stats["routed_mass"] += routed_mass.detach().double().cpu()
            self._epoch_stats["dense_mass"] += pi.sum(dim=0).detach().double().cpu()
        return scores, pi

    def _routing_loss(self, pi):
        eps = 1e-12
        pi_bar = pi.mean(dim=0).clamp_min(eps)
        h = -(pi_bar * pi_bar.log()).sum()
        h_norm = h / math.log(self.num_experts)
        instance_h = -(pi.clamp_min(eps) * pi.clamp_min(eps).log()).sum(dim=-1).mean()
        instance_h_norm = instance_h / math.log(self.num_experts)
        mi_norm = (h_norm - instance_h_norm).clamp_min(0.0)
        # Both terms are normalized to [0, 1].
        coverage_deficit = 1.0 - h_norm
        if self.routing_schedule == "single_stage":
            loss = self.lambda_coverage * coverage_deficit + self.lambda_stage2_mi * instance_h_norm
        elif self.routing_schedule == "instance_only":
            loss = self.lambda_stage2_mi * instance_h_norm
        elif int(self.routing_stage.item()) == 1:
            exploration_deficit = 1.0 - instance_h_norm
            current_step = int(self.global_step.item()) + 1
            exploration_active = current_step <= self.exploration_updates
            loss = (self.lambda_coverage * coverage_deficit +
                    (self.lambda_exploration if exploration_active else 0.0) *
                    exploration_deficit)
        else:
            if self.stage2_objective == "population":
                loss = self.lambda_stage2_mi * h_norm
            elif self.stage2_objective == "instance":
                loss = self.lambda_stage2_mi * instance_h_norm
            elif self.stage2_objective == "mi":
                # Minimize H(E|X)-H(E), with a population-coverage guard.
                loss = (self.lambda_stage2_mi *
                        (instance_h_norm - h_norm) +
                        self.lambda_stage2_coverage * coverage_deficit)
            else:
                loss = (self.lambda_confidence * instance_h_norm +
                        self.lambda_stage2_coverage * coverage_deficit)
        return loss, h_norm, instance_h_norm, mi_norm

    def _mean_anchor_kl(self):
        values = torch.stack([expert.kl_to_template() for expert in self.experts])
        return values.mean(), values

    def _symmetric_info_nce(self, left, right):
        left = F.normalize(left, dim=-1)
        right = F.normalize(right, dim=-1)
        logits = (torch.matmul(left, right.transpose(0, 1)) /
                  self.view_contrast_temperature)
        labels = torch.arange(logits.shape[0], device=logits.device)
        return 0.5 * (F.cross_entropy(logits, labels) +
                      F.cross_entropy(logits.transpose(0, 1), labels))

    def _one_way_info_nce(self, left, right):
        left = F.normalize(left, dim=-1)
        right = F.normalize(right, dim=-1)
        logits = torch.matmul(left, right.transpose(0, 1)) / 0.2
        labels = torch.arange(logits.shape[0], device=logits.device)
        return F.cross_entropy(logits, labels)

    def calculate_loss(self, interaction):
        users, pos_items, neg_items = interaction[0], interaction[1], interaction[2]
        encoded, view_representations = self.encode(return_views=True)
        z_u_all, z_i_all, h_a_u_all, h_a_i_all, h_s_u_all, h_s_i_all = encoded
        z_u = z_u_all[users]
        h_a_u = h_a_u_all[users]
        h_s_u = h_s_u_all[users]

        raw = view_representations["router_inputs"]
        def pair_query(items):
            return tuple(value[users if index % 2 == 0 else items]
                         for index, value in enumerate(raw))
        pos_score, pi_pos = self._pair_scores(
            z_u, z_i_all[pos_items], h_a_u, h_a_i_all[pos_items], h_s_u, h_s_i_all[pos_items], True, router_inputs=pair_query(pos_items))
        neg_score, pi_neg = self._pair_scores(
            z_u, z_i_all[neg_items], h_a_u, h_a_i_all[neg_items], h_s_u, h_s_i_all[neg_items], False, router_inputs=pair_query(neg_items))
        bpr = -F.logsigmoid(pos_score - neg_score).mean()
        # Routing regularization follows Algorithm 2 and is estimated on observed pairs.
        routing, h_norm, instance_h_norm, mi_norm = self._routing_loss(pi_pos)
        mean_anchor_kl, _ = self._mean_anchor_kl()
        anchor_term = self.lambda_anchor * mean_anchor_kl
        if self.lambda_view_contrast > 0 and view_representations["uig"] is not None:
            unique_users = torch.unique(users)
            unique_items = torch.unique(pos_items) + self.n_users
            z_ui = view_representations["ui"]
            z_uig = view_representations["uig"]
            # Equation (19) sums the user- and item-type symmetric losses.
            # Each helper call already contributes the 1/2 average over its
            # two directional InfoNCE terms, so no second 1/2 is applied here.
            view_contrast = (
                self._symmetric_info_nce(z_ui[unique_users], z_uig[unique_users]) +
                self._symmetric_info_nce(z_ui[unique_items], z_uig[unique_items]))
        else:
            view_contrast = bpr.new_zeros(())
        view_contrast_term = self.lambda_view_contrast * view_contrast
        if self.lambda_soil_cl1 > 0 or self.lambda_soil_cl2 > 0:
            side_u = h_a_u + h_s_u
            side_i = h_a_i_all[pos_items] + h_s_i_all[pos_items]
            content_i = z_i_all[pos_items]
            fused_u = z_u + side_u
            soil_cl1 = (
                self._one_way_info_nce(side_i, content_i) +
                self._one_way_info_nce(side_u, z_u))
            soil_cl2 = (
                self._one_way_info_nce(fused_u, content_i) +
                self._one_way_info_nce(fused_u, side_i))
        else:
            soil_cl1 = bpr.new_zeros(())
            soil_cl2 = bpr.new_zeros(())
        soil_cl_term = (
            self.lambda_soil_cl1 * soil_cl1 +
            self.lambda_soil_cl2 * soil_cl2)

        grad_ratio = None
        learnable_logits = [expert.logit for expert in self.experts if expert.mode == "learnable"]
        if self.probe_grad_ratio and learnable_logits:
            bpr_grads = torch.autograd.grad(bpr, learnable_logits, retain_graph=True, allow_unused=True)
            anchor_grads = torch.autograd.grad(
                mean_anchor_kl, learnable_logits, retain_graph=True, allow_unused=True)
            bpr_norm = torch.sqrt(sum((g.square().sum() for g in bpr_grads if g is not None), bpr.new_zeros(())))
            anchor_norm = torch.sqrt(sum(
                (g.square().sum() for g in anchor_grads if g is not None),
                bpr.new_zeros(())))
            grad_ratio = self.lambda_anchor * anchor_norm / bpr_norm.clamp_min(1e-12)

        # The PDF specifies lambda * ||Theta||^2 over all trainable tensors.
        # This also regularizes expert heads absent from this batch's Top-K path.
        l2 = sum((parameter.square().sum() for parameter in self.parameters()
                  if parameter.requires_grad), bpr.new_zeros(()))
        total = bpr + routing + anchor_term + view_contrast_term + soil_cl_term + self.l2_coefficient * l2
        with torch.no_grad():
            self._pending_h_cov = float(h_norm.detach().item())
            top_values = pi_pos.topk(min(3, self.num_experts), dim=-1).values
            self._pending_diagnostics = {
                "positive_events": int(pi_pos.shape[0]),
                "H_cov": self._pending_h_cov,
                "H_inst": float(instance_h_norm.item()),
                "C_conc": float(((pi_pos.square().sum(-1).mean() - 1.0 / self.num_experts)
                                  / (1.0 - 1.0 / self.num_experts)).item()),
                "M3": float(top_values.sum(-1).mean().item()),
                "Lmax": float(pi_pos.mean(0).max().item()),
                "top1_top2_gap": float((top_values[:, 0] - top_values[:, 1]).mean().item()),
            }
            stats = self._epoch_stats
            if float(self.initial_mi_norm.item()) < 0:
                self.initial_h_norm.copy_(h_norm.detach())
                self.initial_instance_h_norm.copy_(instance_h_norm.detach())
                self.initial_mi_norm.copy_(mi_norm.detach())
            stats["steps"] += 1
            stats["bpr"] += bpr.item()
            stats["routing"] += routing.item()
            stats["mean_anchor_kl"] += mean_anchor_kl.item()
            stats["view_contrast"] += view_contrast.item()
            stats["ratio_loss"] += (anchor_term / bpr.clamp_min(1e-12)).item()
            stats["h_norm"] += h_norm.item()
            stats["instance_h_norm"] += instance_h_norm.item()
            stats["mi_norm"] += mi_norm.item()
            if grad_ratio is not None:
                stats["ratio_grad"] += grad_ratio.item()
                stats["ratio_grad_count"] += 1
        return total

    @torch.no_grad()
    def full_sort_predict(self, interaction):
        users = interaction[0]
        encoded, views = self.encode(return_views=True)
        z_u_all, z_i_all, h_a_u_all, h_a_i_all, h_s_u_all, h_s_i_all = encoded
        z_u = z_u_all[users]
        h_a_u = h_a_u_all[users]
        h_s_u = h_s_u_all[users]
        batch_size = users.shape[0]
        result = z_u.new_empty((batch_size, self.n_items))
        for start in range(0, self.n_items, self.eval_item_chunk_size):
            end = min(start + self.eval_item_chunk_size, self.n_items)
            width = end - start
            def expand_user(x):
                return x[:, None, :].expand(batch_size, width, self.embedding_dim).reshape(-1, self.embedding_dim)
            def expand_item(x):
                return x[None, :, :].expand(batch_size, width, self.embedding_dim).reshape(-1, self.embedding_dim)
            chunk_score, _ = self._pair_scores(
                expand_user(z_u), expand_item(z_i_all[start:end]),
                expand_user(h_a_u), expand_item(h_a_i_all[start:end]),
                expand_user(h_s_u), expand_item(h_s_i_all[start:end]), False,
                router_inputs=tuple(
                    expand_user(value[users]) if index % 2 == 0 else expand_item(value[start:end])
                    for index, value in enumerate(views["router_inputs"])))
            result[:, start:end] = chunk_score.view(batch_size, width)
        return result

    def stage_diagnostics(self):
        stages = []
        for index in range(2):
            events = int(self.stage_positive_events[index].item())
            counts = self.stage_selection_counts[index].detach().cpu().tolist()
            stages.append({"stage": index + 1, "positive_events": events,
                           "selection_counts": counts,
                           "slot_shares": [count / (self.top_k * events) for count in counts] if events else None})
        return {"scope": "positive training events; repeated occurrences counted",
                "normalization": "c_e / (K * N), separately within each run and stage",
                "expert_order": TEMPLATE_NAMES, "K": self.top_k, "stages": stages}

    def epoch_diagnostics(self):
        stats = self._epoch_stats
        n = max(stats["steps"], 1)
        usage = stats["usage"].numpy()
        usage = (usage / max(usage.sum(), 1.0)).tolist()
        routed_mass = stats["routed_mass"].numpy()
        routed_mass = (routed_mass / max(routed_mass.sum(), 1.0)).tolist()
        dense_mass = stats["dense_mass"].numpy()
        dense_mass = (dense_mass / max(dense_mass.sum(), 1.0)).tolist()
        return {
            "config_id": self.config_id,
            "routing_stage": int(self.routing_stage.item()),
            "global_step": int(self.global_step.item()),
            "max_optimization_updates": self.max_optimization_updates,
            "exploration_updates": self.exploration_updates,
            "stage2_start_step": int(self.stage2_start_step.item()),
            "epochs_seen": int(self.epochs_seen.item()),
            "routing_trigger_count": int(self.routing_trigger_count.item()),
            "initial_h_norm": float(self.initial_h_norm.item()),
            "initial_instance_h_norm": float(self.initial_instance_h_norm.item()),
            "initial_mi_norm": float(self.initial_mi_norm.item()),
            "steps": int(stats["steps"]),
            "bpr": stats["bpr"] / n,
            "routing_loss": stats["routing"] / n,
            "mean_anchor_kl": stats["mean_anchor_kl"] / n,
            "view_contrast": stats["view_contrast"] / n,
            "ratio_loss": stats["ratio_loss"] / n,
            "ratio_grad": stats["ratio_grad"] / max(stats["ratio_grad_count"], 1),
            "h_norm": stats["h_norm"] / n,
            "instance_h_norm": stats["instance_h_norm"] / n,
            "mi_norm": stats["mi_norm"] / n,
            "blend_alpha": stats["blend_alpha"] / n,
            "fallback_mass": stats["fallback_mass"] / n,
            "expert_usage": usage,
            "expert_routed_mass": routed_mass,
            "expert_dense_mass": dense_mass,
        }

    def template_diagnostics(self):
        rows = []
        for name, expert in zip(TEMPLATE_NAMES, self.experts):
            w = expert.get_weights()
            template = expert.template
            delta = w.detach() - template
            rows.append({
                "name": name,
                "mode": expert.mode,
                "template": template.detach().cpu().tolist(),
                "weight": w.detach().cpu().tolist(),
                "anchor_kl": float(expert.kl_to_template().detach().cpu()),
                "l1_drift": float(delta.abs().sum().detach().cpu()),
                "l2_drift": float(delta.square().sum().sqrt().detach().cpu()),
                "max_abs_drift": float(delta.abs().max().detach().cpu()),
                "entropy": float(-(w.detach().clamp_min(1e-12) * w.detach().clamp_min(1e-12).log()).sum().cpu()),
                "argmax": int(w.detach().argmax().cpu()),
            })
        return rows
