# coding: utf-8

"""MAGNET implemented on the SOIL/MMRec-compatible execution stack.

The framework supplies the standard x_label split, negative sampler and full-sort
evaluator.  This module only implements the model described in the revision plan.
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


class TripletExpert(nn.Module):
    def __init__(self, template_w, dim=64, mode="fixed", dropout=0.1,
                 head="scalar_mlp", metric_score_scale=5.0,
                 anchor_content_scale=1.0, template_adapt_strength=1.0):
        super().__init__()
        self.mode = mode
        self.head = head
        template = torch.tensor(template_w, dtype=torch.float32)
        self.register_buffer("template", template)
        self.register_buffer(
            "template_adapt_strength",
            torch.tensor(float(template_adapt_strength)))
        if mode == "learnable":
            self.logit = nn.Parameter(torch.log(template.clamp_min(1e-8)))
        elif mode == "fixed":
            self.register_buffer("fixed_w", template.clone())
        elif mode != "homogeneous":
            raise ValueError("unknown expert mode: {}".format(mode))

        in_dim = 6 * dim if mode == "homogeneous" else (
            dim if head in {"hadamard_mlp", "behavior_plus_hadamard"} else 2 * dim)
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
        if head == "dot_residual" and mode != "homogeneous":
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if head in {"behavior_plus_scalar", "behavior_plus_hadamard"} and mode != "homogeneous":
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)
        if head == "behavior_plus_dot" and mode != "homogeneous":
            self.residual_logit = nn.Parameter(torch.tensor(-2.1972246))

    def get_weights(self):
        if self.mode == "learnable":
            learned = F.softmax(self.logit, dim=-1)
            rho = self.template_adapt_strength
            return (1.0 - rho) * self.template + rho * learned
        if self.mode == "fixed":
            return self.fixed_w
        return None

    def make_input(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
        if self.mode == "homogeneous":
            return torch.cat([z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i], dim=-1)
        w = self.get_weights()
        x_u = w[0] * z_u + w[1] * h_a_u + w[2] * h_s_u
        x_i = w[0] * z_i + w[1] * h_a_i + w[2] * h_s_i
        return torch.cat([x_u, x_i], dim=-1)

    def forward(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
        behavior_dot = (z_u * z_i).sum(dim=-1)
        if self.head == "behavior_dot" and self.mode != "homogeneous":
            return behavior_dot
        if self.head == "soil_fusion_dot" and self.mode != "homogeneous":
            soil_u = z_u + h_a_u + h_s_u
            soil_i = z_i + h_a_i + h_s_i
            return (soil_u * soil_i).sum(dim=-1)
        if self.mode == "homogeneous" or self.head == "scalar_mlp":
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

    def js_to_template(self):
        if self.mode != "learnable":
            return self.template.new_zeros(())
        w = self.get_weights().clamp_min(1e-8)
        t = self.template.clamp_min(1e-8)
        m = 0.5 * (w + t)
        return 0.5 * (w * (w.log() - m.log())).sum() + 0.5 * (t * (t.log() - m.log())).sum()


class Router(nn.Module):
    def __init__(self, dim=64, num_experts=9, top_k=4, use_modality=True):
        super().__init__()
        self.top_k = top_k
        self.use_modality = use_modality
        # Keep the router architecture fixed for the behavior-only control.
        # That control masks the four modality slots instead of shrinking the
        # gate, so its trainable capacity matches the default router exactly.
        self.gate = nn.Linear(6 * dim, num_experts)
        # Near-uniform dense probabilities at initialization avoid a false MI
        # trigger, while tiny random weights still diversify the Top-K sets.
        nn.init.normal_(self.gate.weight, mean=0.0, std=1.0e-3)
        nn.init.zeros_(self.gate.bias)

    def forward(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i):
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
            self.lambda_routing if configured_coverage is None
            else float(configured_coverage))
        self.lambda_confidence = (
            self.lambda_routing if configured_confidence is None
            else float(configured_confidence))
        self.lambda_stage2_coverage = float(
            config["lambda_stage2_coverage"] or 0.0)
        self.stage2_objective = str(
            config["stage2_objective"] or "legacy").lower()
        if self.stage2_objective not in {"legacy", "mi"}:
            raise ValueError("stage2_objective must be 'legacy' or 'mi'")
        self.lambda_stage2_mi = float(config["lambda_stage2_mi"] or 0.0)
        if self.lambda_stage2_mi < 0.0:
            raise ValueError("lambda_stage2_mi must be non-negative")
        self.lambda_exploration = float(config["lambda_exploration"] or 0.0)
        self.exploration_warmup_epochs = int(
            config["exploration_warmup_epochs"] or 0)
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
        self.lambda_template = float(config["lambda_template"])
        self.lambda_cue_alignment = float(config["lambda_cue_alignment"] or 0.0)
        self.lambda_soil_cl1 = float(config["lambda_soil_cl1"] or 0.0)
        self.lambda_soil_cl2 = float(config["lambda_soil_cl2"] or 0.0)
        self.cue_alignment_temperature = float(config["cue_alignment_temperature"] or 0.2)
        self.entropy_threshold = float(config["entropy_threshold"])
        self.trigger_window = int(config["trigger_window"])
        self.trigger_unit = str(config["trigger_unit"] or "step").lower()
        self.routing_trigger = str(config["routing_trigger"] or "entropy").lower()
        self.mi_threshold = float(config["mi_threshold"] or 0.0)
        self.mi_ema_beta = float(config["mi_ema_beta"] or 0.5)
        self.min_stage1_epochs = int(config["min_stage1_epochs"] or 0)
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
        if self.view_mode == "dv":
            dataset_path = os.path.abspath(os.path.join(
                str(config["data_path"]), str(config["dataset"])))
            if self.aug_graph_source == "magnet":
                graph_path = os.path.join(dataset_path, self.magnet_aug_graph_file)
                payload = torch.load(graph_path, map_location="cpu", weights_only=False)
                metadata = payload.get("metadata", {})
                if metadata.get("split") != "x_label=0 only":
                    raise ValueError("augmented graph is not certified train-only")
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
        if _as_bool(config["input_feature_l2"]):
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

        self.register_buffer("routing_stage", torch.tensor(1, dtype=torch.long))
        self.register_buffer("stage2_start_epoch", torch.tensor(-1, dtype=torch.long))
        self.register_buffer("routing_trigger_count", torch.tensor(0, dtype=torch.long))
        self.register_buffer("epochs_seen", torch.tensor(0, dtype=torch.long))
        self.register_buffer("mi_ema", torch.tensor(-1.0))
        self.register_buffer("mi_prev_ema", torch.tensor(-1.0))
        self.register_buffer("initial_h_norm", torch.tensor(-1.0))
        self.register_buffer("initial_instance_h_norm", torch.tensor(-1.0))
        self.register_buffer("initial_mi_norm", torch.tensor(-1.0))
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
            "mean_js": 0.0,
            "cue_alignment": 0.0,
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

    def post_epoch_processing(self):
        self.epochs_seen.add_(1)
        if self.trigger_unit == "epoch" and int(self.routing_stage.item()) == 1:
            stats = self._epoch_stats
            if self.routing_trigger == "mi":
                trigger_value = stats["mi_norm"] / max(stats["steps"], 1)
                threshold = self.mi_threshold
                previous_ema = float(self.mi_ema.item())
                current_ema = (trigger_value if previous_ema < 0 else
                               self.mi_ema_beta * previous_ema +
                               (1.0 - self.mi_ema_beta) * trigger_value)
                self.mi_prev_ema.fill_(previous_ema)
                self.mi_ema.fill_(current_ema)
                is_growing = previous_ema >= 0 and current_ema > previous_ema
            else:
                trigger_value = stats["h_norm"] / max(stats["steps"], 1)
                threshold = self.entropy_threshold
                is_growing = True
            eligible = int(self.epochs_seen.item()) >= self.min_stage1_epochs
            if eligible and trigger_value >= threshold and is_growing:
                self.routing_trigger_count.add_(1)
            else:
                self.routing_trigger_count.zero_()
            if int(self.routing_trigger_count.item()) >= self.trigger_window:
                self.routing_stage.fill_(2)
                self.stage2_start_epoch.copy_(self.epochs_seen)
        stats = self.epoch_diagnostics()
        return "MAGNET_DIAGNOSTICS " + json.dumps(stats, sort_keys=True)

    def encode(self):
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        def propagate(adjacency):
            layers = [ego]
            current = ego
            for _ in range(self.n_ui_layers):
                current = torch.sparse.mm(adjacency, current)
                layers.append(current)
            return torch.stack(layers, dim=1).mean(dim=1)

        z = propagate(self.norm_adj)
        if self.view_mode == "dv":
            z_aug = propagate(self.aug_norm_adj)
            z = (1.0 - self.aug_view_weight) * z + self.aug_view_weight * z_aug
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
        if self.cue_normalization == "l2_all":
            z_u, z_i = F.normalize(z_u, dim=-1), F.normalize(z_i, dim=-1)
            h_a_i, h_s_i = F.normalize(h_a_i, dim=-1), F.normalize(h_s_i, dim=-1)
        elif self.cue_normalization == "layernorm_all":
            z_u, z_i = F.layer_norm(z_u, (self.embedding_dim,)), F.layer_norm(z_i, (self.embedding_dim,))
            h_a_i = F.layer_norm(h_a_i, (self.embedding_dim,))
            h_s_i = F.layer_norm(h_s_i, (self.embedding_dim,))
        elif self.cue_normalization == "l2_content":
            h_a_i, h_s_i = F.normalize(h_a_i, dim=-1), F.normalize(h_s_i, dim=-1)
        elif self.cue_normalization not in {"none", "input_l2"}:
            raise ValueError("unknown cue normalization: {}".format(self.cue_normalization))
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
        if self.cue_normalization == "l2_all":
            h_a_u, h_s_u = F.normalize(h_a_u, dim=-1), F.normalize(h_s_u, dim=-1)
        elif self.cue_normalization == "layernorm_all":
            h_a_u = F.layer_norm(h_a_u, (self.embedding_dim,))
            h_s_u = F.layer_norm(h_s_u, (self.embedding_dim,))
        elif self.cue_normalization == "l2_content":
            h_a_u, h_s_u = F.normalize(h_a_u, dim=-1), F.normalize(h_s_u, dim=-1)
        return z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i

    def _pair_scores(self, z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i, collect_stats=False):
        pi, selected, selected_weight = self.router(z_u, z_i, h_a_u, h_a_i, h_s_u, h_s_i)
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
                    1, int(self.epochs_seen.item() -
                           self.stage2_start_epoch.item()) + 1)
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
        if self.training and self.trigger_unit == "step" and int(self.routing_stage.item()) == 1:
            if h_norm.detach().item() >= self.entropy_threshold:
                self.routing_trigger_count.add_(1)
            else:
                self.routing_trigger_count.zero_()
            if int(self.routing_trigger_count.item()) >= self.trigger_window:
                self.routing_stage.fill_(2)
                self.stage2_start_epoch.copy_(self.epochs_seen)

        # Both terms are normalized to [0, 1].
        coverage_deficit = 1.0 - h_norm
        if self.routing_trigger == "mi":
            if int(self.routing_stage.item()) == 1:
                exploration_deficit = 1.0 - instance_h_norm
                exploration_active = (
                    self.exploration_warmup_epochs <= 0 or
                    int(self.epochs_seen.item()) < self.exploration_warmup_epochs)
                loss = (self.lambda_coverage * coverage_deficit +
                        (self.lambda_exploration if exploration_active else 0.0) *
                        exploration_deficit)
            else:
                if self.stage2_objective == "mi":
                    # Minimize conditional routing entropy while preserving
                    # population-level expert diversity. This is the negative
                    # mutual-information objective H(E|X) - H(E), with an
                    # optional extra coverage guard for finite mini-batches.
                    loss = (self.lambda_stage2_mi *
                            (instance_h_norm - h_norm) +
                            self.lambda_stage2_coverage * coverage_deficit)
                else:
                    loss = (self.lambda_confidence * instance_h_norm +
                            self.lambda_stage2_coverage * coverage_deficit)
            return loss, h_norm, instance_h_norm, mi_norm

        if int(self.routing_stage.item()) == 1:
            loss = self.lambda_coverage * coverage_deficit
        else:
            loss = self.lambda_confidence * h_norm * instance_h
        return loss, h_norm, instance_h_norm, mi_norm

    def _mean_js(self):
        values = torch.stack([expert.js_to_template() for expert in self.experts])
        return values.mean(), values

    def _symmetric_info_nce(self, left, right):
        left = F.normalize(left, dim=-1)
        right = F.normalize(right, dim=-1)
        logits = torch.matmul(left, right.transpose(0, 1)) / self.cue_alignment_temperature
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
        z_u_all, z_i_all, h_a_u_all, h_a_i_all, h_s_u_all, h_s_i_all = self.encode()
        z_u = z_u_all[users]
        h_a_u = h_a_u_all[users]
        h_s_u = h_s_u_all[users]

        pos_score, pi_pos = self._pair_scores(
            z_u, z_i_all[pos_items], h_a_u, h_a_i_all[pos_items], h_s_u, h_s_i_all[pos_items], True)
        neg_score, pi_neg = self._pair_scores(
            z_u, z_i_all[neg_items], h_a_u, h_a_i_all[neg_items], h_s_u, h_s_i_all[neg_items], True)
        bpr = -F.logsigmoid(pos_score - neg_score).mean()
        # Routing regularization follows Algorithm 2 and is estimated on observed pairs.
        routing, h_norm, instance_h_norm, mi_norm = self._routing_loss(pi_pos)
        mean_js, _ = self._mean_js()
        template_term = self.lambda_template * mean_js
        if self.lambda_cue_alignment > 0:
            cue_alignment = 0.25 * (
                self._symmetric_info_nce(z_i_all[pos_items], h_a_i_all[pos_items]) +
                self._symmetric_info_nce(z_i_all[pos_items], h_s_i_all[pos_items]) +
                self._symmetric_info_nce(z_u, h_a_u) +
                self._symmetric_info_nce(z_u, h_s_u))
        else:
            cue_alignment = bpr.new_zeros(())
        cue_alignment_term = self.lambda_cue_alignment * cue_alignment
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
            js_grads = torch.autograd.grad(mean_js, learnable_logits, retain_graph=True, allow_unused=True)
            bpr_norm = torch.sqrt(sum((g.square().sum() for g in bpr_grads if g is not None), bpr.new_zeros(())))
            js_norm = torch.sqrt(sum((g.square().sum() for g in js_grads if g is not None), bpr.new_zeros(())))
            grad_ratio = self.lambda_template * js_norm / bpr_norm.clamp_min(1e-12)

        total = bpr + routing + template_term + cue_alignment_term + soil_cl_term
        with torch.no_grad():
            stats = self._epoch_stats
            if float(self.initial_mi_norm.item()) < 0:
                self.initial_h_norm.copy_(h_norm.detach())
                self.initial_instance_h_norm.copy_(instance_h_norm.detach())
                self.initial_mi_norm.copy_(mi_norm.detach())
            stats["steps"] += 1
            stats["bpr"] += bpr.item()
            stats["routing"] += routing.item()
            stats["mean_js"] += mean_js.item()
            stats["cue_alignment"] += cue_alignment.item()
            stats["ratio_loss"] += (template_term / bpr.clamp_min(1e-12)).item()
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
        z_u_all, z_i_all, h_a_u_all, h_a_i_all, h_s_u_all, h_s_i_all = self.encode()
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
                expand_user(h_s_u), expand_item(h_s_i_all[start:end]), False)
            result[:, start:end] = chunk_score.view(batch_size, width)
        return result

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
            "epochs_seen": int(self.epochs_seen.item()),
            "routing_trigger_count": int(self.routing_trigger_count.item()),
            "mi_ema": float(self.mi_ema.item()),
            "mi_prev_ema": float(self.mi_prev_ema.item()),
            "initial_h_norm": float(self.initial_h_norm.item()),
            "initial_instance_h_norm": float(self.initial_instance_h_norm.item()),
            "initial_mi_norm": float(self.initial_mi_norm.item()),
            "steps": int(stats["steps"]),
            "bpr": stats["bpr"] / n,
            "routing_loss": stats["routing"] / n,
            "mean_js": stats["mean_js"] / n,
            "cue_alignment": stats["cue_alignment"] / n,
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
            if w is None:
                rows.append({"name": name, "mode": "homogeneous"})
                continue
            delta = w.detach() - template
            rows.append({
                "name": name,
                "mode": expert.mode,
                "template": template.detach().cpu().tolist(),
                "weight": w.detach().cpu().tolist(),
                "js": float(expert.js_to_template().detach().cpu()),
                "l1_drift": float(delta.abs().sum().detach().cpu()),
                "l2_drift": float(delta.square().sum().sqrt().detach().cpu()),
                "max_abs_drift": float(delta.abs().max().detach().cpu()),
                "entropy": float(-(w.detach().clamp_min(1e-12) * w.detach().clamp_min(1e-12).log()).sum().cpu()),
                "argmax": int(w.detach().argmax().cpu()),
            })
        return rows
