import ast
import importlib.util
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_parameter_audit_module():
    path = ROOT / "scripts/audit_parameters.py"
    spec = importlib.util.spec_from_file_location("audit_parameters", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReleaseContractTest(unittest.TestCase):
    def test_python_sources_parse(self):
        for path in ROOT.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_paper_template_simplex(self):
        path = ROOT / "configs/paper/templates_alpha0.6_beta0.2_delta0.5_epsilon0.1.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(len(payload["templates"]), 9)
        for name, weights in payload["templates"].items():
            self.assertEqual(len(weights), 3, name)
            self.assertTrue(all(value >= 0 for value in weights), name)
            self.assertAlmostEqual(sum(weights), 1.0, places=8, msg=name)

    def test_paper_profile_core_contract(self):
        path = ROOT / "configs/paper/magnet_dv.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(config["view_mode"], "dv")
        self.assertEqual(config["num_experts"], 9)
        self.assertEqual(config["router_top_k"], 4)
        self.assertEqual(config["magnet_graph_k"], 20)
        self.assertEqual(config["magnet_graph_r"], 200)
        self.assertEqual(config["seed"], [9, 672, 5368, 12784, 2025])
        self.assertEqual(config["routing_trigger"], "entropy")
        self.assertEqual(config["trigger_window"], 4)

    def test_embedded_templates_match_paper_file(self):
        source = (ROOT / "models/magnet.py").read_text(encoding="utf-8")
        module = ast.parse(source)
        assignment = next(
            node for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == "DEFAULT_TEMPLATES"
                    for target in node.targets))
        pairs = ast.literal_eval(assignment.value.args[0])
        embedded = dict(pairs)
        paper = json.loads((
            ROOT / "configs/paper/templates_alpha0.6_beta0.2_delta0.5_epsilon0.1.json"
        ).read_text(encoding="utf-8"))["templates"]
        self.assertEqual(embedded, paper)

    def test_microlens_adapter_and_statistics(self):
        adapter = (ROOT / "configs/dataset/microlens.yaml").read_text(encoding="utf-8")
        self.assertRegex(adapter, r"(?m)^inter_file_name:\s*microlens\.inter$")
        self.assertRegex(adapter, r"(?m)^vision_feature_file:\s*image_feat\.npy$")
        self.assertRegex(adapter, r"(?m)^text_feature_file:\s*text_feat\.npy$")
        preparer = (ROOT / "scripts/prepare_microlens.py").read_text(encoding="utf-8")
        for value in ("100000", "19738", "719405"):
            self.assertTrue(re.search(r"\b{}\b".format(value), preparer))

    def test_no_appledouble_or_bytecode(self):
        bad = [
            str(path.relative_to(ROOT)) for path in ROOT.rglob("*")
            if path.is_file() and (path.name.startswith("._") or path.suffix == ".pyc")
        ]
        self.assertEqual(bad, [])

    def test_parameter_accounting_contract(self):
        audit = load_parameter_audit_module()
        cases = {
            "baby": (19445, 7050, 1995072, 2065042),
            "elec": (192403, 63001, 16645248, 16715218),
        }
        for dataset, (n_users, n_items, soil_total, magnet_total) in cases.items():
            soil = audit.soil_default_formula(
                n_users, n_items, 4096, 384, embedding_dim=64)
            magnet = audit.magnet_default_formula(
                n_users, n_items, 4096, 384,
                embedding_dim=64, num_experts=9,
                router_use_modality=True)
            self.assertEqual(sum(soil.values()), soil_total, dataset)
            self.assertEqual(sum(magnet.values()), magnet_total, dataset)

    def test_sv_dv_profiles_share_trainable_architecture(self):
        sv = json.loads((
            ROOT / "configs/paper/magnet_sv.json"
        ).read_text(encoding="utf-8"))
        dv = json.loads((
            ROOT / "configs/paper/magnet_dv.json"
        ).read_text(encoding="utf-8"))
        non_architecture = {
            "config_id", "view_mode", "aug_graph_source", "aug_view_weight",
            "magnet_graph_k", "magnet_graph_r",
        }
        for key in non_architecture:
            sv.pop(key, None)
            dv.pop(key, None)
        self.assertEqual(sv, dv)

    def test_behavior_only_router_retains_capacity(self):
        source = (ROOT / "models/magnet.py").read_text(encoding="utf-8")
        self.assertIn("self.gate = nn.Linear(6 * dim, num_experts)", source)
        self.assertIn("h_a_u = torch.zeros_like(h_a_u)", source)
        self.assertIn("h_a_i = torch.zeros_like(h_a_i)", source)
        self.assertIn("h_s_u = torch.zeros_like(h_s_u)", source)
        self.assertIn("h_s_i = torch.zeros_like(h_s_i)", source)
        audit = load_parameter_audit_module()
        common = (19445, 7050, 4096, 384)
        full = audit.magnet_default_formula(*common, router_use_modality=True)
        behavior_only = audit.magnet_default_formula(
            *common, router_use_modality=False)
        self.assertEqual(full, behavior_only)

    def test_default_head_does_not_register_metric_mlp(self):
        source = (ROOT / "models/magnet.py").read_text(encoding="utf-8")
        module = ast.parse(source)
        assignment = next(
            node for node in module.body
            if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name)
                    and target.id == "METRIC_MLP_HEADS"
                    for target in node.targets))
        metric_heads = ast.literal_eval(assignment.value)
        self.assertNotIn("scalar_mlp", metric_heads)
        self.assertEqual(metric_heads, {
            "metric_expert", "raw_metric_expert",
            "anchored_metric", "metric_vector",
        })
        self.assertIn("if head in METRIC_MLP_HEADS:", source)
        metric_block = source.split("if head in METRIC_MLP_HEADS:", 1)[1]
        self.assertIn("self.metric_mlp = nn.Sequential", metric_block)

    def test_model_string_counts_requires_grad_only(self):
        source = (
            ROOT / "common/abstract_recommender.py"
        ).read_text(encoding="utf-8")
        self.assertIn("if parameter.requires_grad", source)


if __name__ == "__main__":
    unittest.main()
