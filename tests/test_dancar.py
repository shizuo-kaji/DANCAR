"""Mathematical invariant, constructive theorem, optimization, and CLI tests for dancar."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest

import dancar


def test_graph_io_chains_gzip_pajek_and_labels(tmp_path: Path) -> None:
    # 1. Chain CSV with whitespace and comments
    chain_csv = tmp_path / "chains.csv"
    chain_csv.write_text("# comment\n 0, 1 , 2 \n2, 3\n2, 3\n1, 1\n99\n", encoding="utf-8")
    g = dancar.load_graph(chain_csv)
    assert g.nodes == (0, 1, 2, 3, 99)
    assert g.n_edges == 3
    assert set(g.labeled_edges()) == {(0, 1), (1, 2), (2, 3)}

    # 2. Gzipped CSV with header and string labels
    gz_path = tmp_path / "rel.csv.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write("source,target\ncat,animal\nanimal,entity\n")
    g_str = dancar.load_graph(gz_path)
    assert set(g_str.nodes) == {"cat", "animal", "entity"}
    assert set(g_str.labeled_edges()) == {("cat", "animal"), ("animal", "entity")}

    # 3. Transitive closure adds (cat -> entity)
    g_tc = g_str.transitive_closure()
    assert set(g_tc.labeled_edges()) == {("cat", "animal"), ("animal", "entity"), ("cat", "entity")}

    # 4. Pajek .net format
    net_path = tmp_path / "toy.net"
    net_path.write_text(
        '*vertices 3\n1 "u"\n2 "v"\n3 "w"\n*arcs\n1 2\n*edges\n2 3\n',
        encoding="utf-8",
    )
    g_net = dancar.load_graph(net_path)
    assert g_net.n_nodes == 3
    assert set(g_net.labeled_edges()) == {("u", "v"), ("v", "w"), ("w", "v")}

    # 5. Train/test split preserves full vertex universe
    full_g = dancar.directed_cycle_graph(10)
    tr_g, test_e = full_g.train_test_split(test_fraction=0.4, seed=123)
    assert tr_g.nodes == full_g.nodes
    assert tr_g.n_edges + test_e.shape[0] == full_g.n_edges
    overlap = tr_g.has_edges_indexed(test_e[:, 0], test_e[:, 1])
    assert not np.any(overlap)


@pytest.mark.parametrize("dim", [2, 5, 16])
@pytest.mark.parametrize("dag_factor", [0.0, 1.0])
def test_reconstruct_kdtree_matches_chunked_and_bruteforce(dim: int, dag_factor: float) -> None:
    rng = np.random.default_rng(dim * 10 + int(dag_factor))
    n = 140
    centers = rng.normal(size=(n, dim))
    radii = rng.uniform(0.2, 2.2, size=n)
    anchors = centers.copy() if dag_factor > 0 else centers + rng.normal(scale=0.5, size=(n, dim))

    e_kd = dancar.reconstruct_edges(centers, radii, anchors, dag_factor=dag_factor, method="kdtree")
    e_ch = dancar.reconstruct_edges(centers, radii, anchors, dag_factor=dag_factor, method="chunked", chunk_size=37)

    # Brute-force reference
    dists = np.linalg.norm(centers[:, None, :] - anchors[None, :, :], axis=-1)
    np.fill_diagonal(dists, np.inf)
    iu, iv = np.nonzero(dists + dag_factor * radii[None, :] < radii[:, None])
    e_bf = np.column_stack((iu, iv))

    np.testing.assert_array_equal(e_kd, e_bf)
    np.testing.assert_array_equal(e_ch, e_bf)


def test_arrangement_serialization_roundtrip_and_legacy_csv(tmp_path: Path) -> None:
    arr = dancar.Arrangement(
        centers=np.array([[0.0, 1.0], [2.0, -1.0]]),
        radii=np.array([1.5, 0.8]),
        anchors=np.array([[0.2, 0.9], [1.9, -0.8]]),
        dag_factor=0.0,
        nodes=("alpha", "beta"),
    )
    for ext, saver, loader in [
        (".csv", arr.save_csv, dancar.load_arrangement),
        (".json", arr.save_json, dancar.load_arrangement),
        (".npz", arr.save_npz, dancar.load_arrangement),
    ]:
        p = tmp_path / f"arr{ext}"
        saver(p)
        loaded = loader(p)
        assert loaded.nodes == ("alpha", "beta")
        np.testing.assert_allclose(loaded.centers, arr.centers, atol=1e-4)
        np.testing.assert_allclose(loaded.radii, arr.radii, atol=1e-4)
        np.testing.assert_allclose(loaded.anchors, arr.anchors, atol=1e-4)

    # Legacy headerless CSV (radius, anchor_x, anchor_y, center_x, center_y)
    legacy_p = tmp_path / "legacy.csv"
    legacy_p.write_text("1.5,0.2,0.9,0.0,1.0\n0.8,1.9,-0.8,2.0,-1.0\n", encoding="utf-8")
    leg = dancar.Arrangement.load_csv(legacy_p, legacy_layout="anchor_first")
    np.testing.assert_allclose(leg.centers, arr.centers)
    np.testing.assert_allclose(leg.anchors, arr.anchors)


def test_f1_metric_regression_when_precision_plus_recall_below_one() -> None:
    # Legacy graphUtil.py had `max((recall + precision), 1)` which produced 0.18 instead of 0.30!
    nodes = tuple(range(10))
    # 10 true edges, 10 predicted edges, 3 overlapping -> P = 0.3, R = 0.3, F1 = 0.3
    true_edges = [(0, i) for i in range(1, 10)] + [(1, 2)]
    pred_edges = [(0, 1), (0, 2), (0, 3)] + [(2, i) for i in range(3, 10)]
    g_true = dancar.DirectedGraph.from_edgelist(true_edges, nodes=nodes)
    g_pred = dancar.DirectedGraph.from_edgelist(pred_edges, nodes=nodes)

    m = dancar.evaluate_reconstruction(g_true, g_pred)
    assert m.tp == 3
    assert m.fp == 7
    assert m.fn == 7
    assert m.precision == pytest.approx(0.3)
    assert m.recall == pytest.approx(0.3)
    assert m.f1 == pytest.approx(0.3)


@pytest.mark.parametrize("branching,depth", [(1, 5), (2, 4), (3, 4), (5, 3)])
def test_proposition1_exact_tree_embedding_f1_is_one(branching: int, depth: int) -> None:
    tree = dancar.balanced_tree_graph(branching=branching, depth=depth)
    arr = dancar.embed_tree_exact(tree)
    metrics = dancar.evaluate_reconstruction(tree, arr)
    assert metrics.f1 == 1.0
    assert metrics.fp == 0
    assert metrics.fn == 0
    assert metrics.anchor_violations == 0


def test_proposition1_forest_and_invalid_cycle_rejection() -> None:
    forest = dancar.DirectedGraph.from_edgelist([(0, 1), (0, 2), (10, 11), (10, 12)])
    arr = dancar.embed_tree_exact(forest)
    assert dancar.evaluate_reconstruction(forest, arr).f1 == 1.0

    cyc = dancar.directed_cycle_graph(3)
    with pytest.raises(ValueError, match="no root|cycle"):
        dancar.embed_tree_exact(cyc)


@pytest.mark.parametrize("dim", [2, 5])
def test_proposition2_poincare_to_dancar_exact_equivalence(dim: int) -> None:
    rng = np.random.default_rng(2020 + dim)
    n = 45
    raw = rng.normal(size=(n, dim))
    radii_ball = rng.uniform(0.05, 0.92, size=(n, 1))
    pts = raw / np.linalg.norm(raw, axis=1, keepdims=True) * radii_ball
    hyp_thresholds = rng.uniform(0.4, 1.6, size=n)

    arr = dancar.poincare_to_dancar(pts, hyp_thresholds)
    viol, _, _ = arr.anchor_violations(tol=1e-12)
    assert viol == 0

    # Check exact equivalence: d_Poincare(x_w, x_v) <= r_v  <==>  ||x_w - c_v||_2 <= R_v
    d_hyp = dancar.poincare_distance(pts[None, :, :], pts[:, None, :])  # [v, w]
    hyp_adj = d_hyp <= (hyp_thresholds[:, None] + 1e-12)
    np.fill_diagonal(hyp_adj, False)

    d_euc = np.linalg.norm(arr.centers[:, None, :] - arr.anchors[None, :, :], axis=-1)
    euc_adj = d_euc <= (arr.radii[:, None] + 1e-12)
    np.fill_diagonal(euc_adj, False)

    np.testing.assert_array_equal(euc_adj, hyp_adj)


def test_dancar_separates_cycles_and_nontransitive_chains_unlike_disk_embedding() -> None:
    # 1. Directed 3-cycle (Paper Figure 6): impossible for Disk Embedding, exact for DANCAR
    g_cycle = dancar.directed_cycle_graph(3)
    res_dancar_cyc = dancar.fit_dancar(
        g_cycle,
        dancar.DANCARConfig(dim=2, epochs=350, margin=0.05, learning_rate=0.05, seed=11, device="cpu"),
    )
    res_disk_cyc = dancar.fit_disk_embedding(
        g_cycle, dim=2, epochs=350, margin=0.05, learning_rate=0.05, seed=11, device="cpu"
    )
    assert res_dancar_cyc.metrics.f1 == 1.0
    assert res_dancar_cyc.metrics.anchor_violations == 0
    assert res_disk_cyc.metrics.f1 < 1.0

    # 2. Non-transitive chain A -> B -> C without A -> C (Paper Figure 4 Left)
    g_chain = dancar.non_transitive_triplet_graph("chain")
    res_dancar_ch = dancar.fit_dancar(
        g_chain,
        dancar.DANCARConfig(dim=2, epochs=350, margin=0.05, learning_rate=0.05, seed=11, device="cpu"),
    )
    res_disk_ch = dancar.fit_disk_embedding(
        g_chain, dim=2, epochs=350, margin=0.05, learning_rate=0.05, seed=11, device="cpu"
    )
    assert res_dancar_ch.metrics.f1 == 1.0
    assert res_disk_ch.metrics.f1 < 1.0

    # 3. Paper Figure 10 topology-sensitivity pair (9 nodes)
    g_path_cyc, g_cyc_cyc = dancar.figure10_pair()
    for g10 in (g_path_cyc, g_cyc_cyc):
        res10 = dancar.fit_dancar(
            g10,
            dancar.DANCARConfig(dim=2, epochs=500, margin=0.05, learning_rate=0.05, seed=7, device="cpu"),
        )
        assert res10.metrics.f1 == 1.0


def test_bundled_datasets_and_cli_workflow(tmp_path: Path) -> None:
    infos = {d.name: d for d in dancar.list_datasets()}
    for key in ("uk", "circle", "path_plus_cycle", "cycle_plus_cycle", "tokugawa", "twitter_1000"):
        g = dancar.load_dataset(key)
        assert g.n_nodes == infos[key].n_nodes
        assert g.n_edges == infos[key].n_edges

    out_dir = tmp_path / "uk_fit"
    rc = dancar.cli.main(
        ["fit", "uk", "-o", str(out_dir), "-e", "300", "-d", "2", "--device", "cpu", "--plot", "--quiet"]
    )
    assert rc == 0
    assert (out_dir / "arrangement.csv").is_file()
    assert (out_dir / "arrangement.png").is_file()
    assert (out_dir / "metrics.json").is_file()

    rec_csv = tmp_path / "rec.csv"
    assert dancar.cli.main(["reconstruct", str(out_dir / "arrangement.json"), "-o", str(rec_csv)]) == 0
    assert rec_csv.is_file()
    assert dancar.cli.main(["evaluate", "uk", str(out_dir / "arrangement.csv")]) == 0


def test_web_demo_i18n_completeness() -> None:
    from html.parser import HTMLParser
    import re

    repo_root = Path(__file__).resolve().parents[1]
    docs_dir = repo_root / "docs"
    jp_re = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")

    i18n_src = (docs_dir / "js" / "i18n.js").read_text(encoding="utf-8")
    en_block, ja_block = i18n_src.split("ja: {", 1)
    en_keys = set(re.findall(r"^\s*([A-Za-z0-9_]+)\s*:", en_block, flags=re.M)) - {"en"}
    ja_keys = set(re.findall(r"^\s*([A-Za-z0-9_]+)\s*:", ja_block, flags=re.M))
    assert en_keys == ja_keys

    for match in re.finditer(r'([A-Za-z0-9_]+)\s*:\s*\n?\s*"([^"]*)"', en_block):
        key, val = match.group(1), match.group(2)
        if key != "langToggle":
            assert not jp_re.search(val), f"Japanese text leaked into I18N.en[{key}]: {val}"

    for js_name in ("app.js", "canvas_views.js", "math_kernels.js"):
        js_txt = (docs_dir / "js" / js_name).read_text(encoding="utf-8")
        assert not jp_re.search(js_txt), f"Hardcoded Japanese text found in {js_name}"

    void_tags = {"meta", "link", "hr", "br", "input", "img"}

    class _AuditParser(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.stack: list[tuple[str, str | None, set[str]]] = []
            self.used_keys: set[str] = set()
            self.unlocalized_jp: list[str] = []

        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            ad = dict(attrs)
            if ad.get("data-i18n"):
                self.used_keys.add(str(ad["data-i18n"]))
            if tag.lower() not in void_tags:
                classes = set((ad.get("class") or "").split())
                self.stack.append((tag, ad.get("data-i18n"), classes))

        def handle_endtag(self, tag: str) -> None:
            if tag.lower() not in void_tags and self.stack:
                self.stack.pop()

        def handle_data(self, data: str) -> None:
            s = data.strip()
            if not s:
                return
            tags = [t for t, _, _ in self.stack]
            if "script" in tags or "style" in tags:
                return
            localized = any(k is not None or "lang-ja" in c for _, k, c in self.stack)
            if jp_re.search(s) and not localized:
                self.unlocalized_jp.append(s)

    parser = _AuditParser()
    parser.feed((docs_dir / "index.html").read_text(encoding="utf-8"))
    assert parser.used_keys <= en_keys
    assert not parser.unlocalized_jp, f"Unlocalized Japanese HTML text: {parser.unlocalized_jp}"

