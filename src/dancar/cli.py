"""Command-line interface for the modernized DANCAR package."""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import shutil
import sys
from typing import Sequence
import webbrowser

import numpy as np

from .arrangement import Arrangement, load_arrangement
from .constructive import embed_tree_exact, poincare_to_dancar
from .datasets import dataset_path, list_datasets, load_dataset
from .graph import DirectedGraph, load_graph, save_graph
from .metrics import evaluate_link_prediction, evaluate_reconstruction
from .trainer import DANCARConfig, EpochRecord, fit_dancar


def _resolve_graph(spec: str) -> DirectedGraph:
    p = Path(spec)
    if p.is_file():
        return load_graph(p)
    try:
        return load_dataset(spec)
    except KeyError:
        raise FileNotFoundError(
            f"Input {spec!r} is neither an existing file nor a bundled dataset name."
        ) from None


def _cmd_fit(args: argparse.Namespace) -> int:
    graph = _resolve_graph(args.input)
    val_graph = _resolve_graph(args.validation) if args.validation else None
    if val_graph is not None and val_graph.nodes != graph.nodes:
        # Ensure training graph shares the full vertex universe when evaluating link prediction
        graph = DirectedGraph.from_edgelist(graph.labeled_edges(), nodes=val_graph.nodes)

    cfg = DANCARConfig(
        dim=args.dim,
        mode=args.mode,
        dag_factor=args.dag_factor,
        epochs=args.epochs,
        batch_size_pos=args.batch_pos,
        batch_size_neg=args.batch_neg,
        margin=args.margin,
        learning_rate=args.lr,
        lr_schedule=args.lr_schedule,
        weight_decay=args.weight_decay,
        lambda_pos=args.lambda_pos,
        lambda_neg=args.lambda_neg,
        lambda_anchor=0.0 if args.mode == "disk" else args.lambda_anchor,
        lambda_uniform_radius=args.lambda_uniform_radius,
        neg_sampling=args.neg_sampling,
        eval_every=args.eval_every,
        device=args.device,
        seed=args.seed,
    )

    print(
        f"[dancar] Fitting mode={cfg.mode} dim={cfg.dim} on |V|={graph.n_nodes}, |E|={graph.n_edges} "
        f"(epochs={cfg.epochs}, device={cfg.device})"
    )

    def _on_epoch(rec: EpochRecord) -> None:
        if args.quiet:
            return
        if rec.val_f1 is not None:
            print(
                f"  epoch {rec.epoch:4d}/{cfg.epochs} ({rec.elapsed_sec:5.1f}s) "
                f"loss={rec.loss_total:.5f} (pos={rec.loss_pos:.4f}, neg={rec.loss_neg:.4f}, anc={rec.loss_anc:.4f}) "
                f"F1={rec.val_f1:.4f} P={rec.val_precision:.4f} R={rec.val_recall:.4f}"
            )

    init_arr = load_arrangement(args.init) if args.init else None
    result = fit_dancar(graph, cfg, val_graph=val_graph, init_arrangement=init_arr, callback=_on_epoch)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    result.arrangement.save_csv(outdir / "arrangement.csv")
    result.arrangement.save_json(outdir / "arrangement.json")

    rec_graph = result.arrangement.reconstruct_graph()
    save_graph(rec_graph, outdir / "reconstructed_edges.csv")

    summary = {
        "config": cfg.to_dict(),
        "device_used": result.device_used,
        "best_epoch": result.best_epoch,
        "metrics": result.metrics.to_dict(),
    }
    if val_graph is not None and val_graph.n_edges > graph.n_edges:
        lp = evaluate_link_prediction(val_graph, graph, result.arrangement, seed=cfg.seed)
        summary["link_prediction"] = lp.to_dict()

    with open(outdir / "metrics.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    if args.plot:
        from .viz import plot_arrangement, plot_hub_neighborhoods, plot_training_history

        plot_training_history(result.history, out_path=outdir / "training_history.png")
        if cfg.dim >= 2:
            target = val_graph if val_graph is not None else graph
            plot_arrangement(
                result.arrangement,
                target,
                out_path=outdir / "arrangement.png",
                show_edges=target.n_nodes <= 30,
            )
            if target.n_nodes >= 10 and target.n_edges > 0:
                plot_hub_neighborhoods(result.arrangement, target, out_path=outdir / "hub_neighborhoods.png")

    m = result.metrics
    print(
        f"[dancar] Completed (best epoch {result.best_epoch}, device={result.device_used}): "
        f"F1={m.f1:.4f}, Precision={m.precision:.4f}, Recall={m.recall:.4f}, "
        f"TP={m.tp}, FP={m.fp}, FN={m.fn} -> saved to {outdir}"
    )
    return 0


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    arr = load_arrangement(args.arrangement)
    rec_g = arr.reconstruct_graph(strict=not args.non_strict)
    save_graph(rec_g, args.output)
    viol, rate, _ = arr.anchor_violations()
    print(
        f"[dancar] Reconstructed {rec_g.n_edges} directed edges across {rec_g.n_nodes} nodes "
        f"(anchor violations: {viol}/{arr.n_nodes} = {rate:.4f}) -> {args.output}"
    )
    return 0


def _cmd_evaluate(args: argparse.Namespace) -> int:
    gt = _resolve_graph(args.ground_truth)
    pred_path = Path(args.predicted)
    if pred_path.suffix.lower() in {".json", ".npz"}:
        pred_obj: Arrangement | DirectedGraph = load_arrangement(pred_path)
    else:
        # Check if CSV is an arrangement or an edge list
        try:
            pred_obj = Arrangement.load_csv(pred_path)
            if pred_obj.n_nodes != gt.n_nodes:
                pred_obj = load_graph(pred_path, nodes=gt.nodes)
        except Exception:
            pred_obj = load_graph(pred_path, nodes=gt.nodes)

    if args.train and isinstance(pred_obj, Arrangement):
        train_g = _resolve_graph(args.train)
        lp = evaluate_link_prediction(gt, train_g, pred_obj)
        print(json.dumps(lp.to_dict(), indent=2, ensure_ascii=False))
    else:
        metrics = evaluate_reconstruction(gt, pred_obj)
        print(json.dumps(metrics.to_dict(), indent=2, ensure_ascii=False))
    return 0


def _cmd_tree(args: argparse.Namespace) -> int:
    graph = _resolve_graph(args.input)
    arr = embed_tree_exact(graph, root_radius=args.root_radius)
    metrics = evaluate_reconstruction(graph, arr)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    arr.save_csv(outdir / "arrangement.csv")
    arr.save_json(outdir / "arrangement.json")
    if args.plot:
        from .viz import plot_arrangement

        plot_arrangement(arr, graph, out_path=outdir / "tree_arrangement.png", show_edges=graph.n_nodes <= 40)
    print(
        f"[dancar] Exact R^2 tree embedding (Algorithm 1): |V|={graph.n_nodes}, |E|={graph.n_edges}, "
        f"F1={metrics.f1:.4f} (FP={metrics.fp}, FN={metrics.fn}) -> {outdir}"
    )
    return 0


def _cmd_poincare(args: argparse.Namespace) -> int:
    pts = np.loadtxt(Path(args.input), delimiter=",", ndmin=2)
    arr = poincare_to_dancar(pts, args.radius)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    arr.save_csv(outdir / "arrangement.csv")
    arr.save_json(outdir / "arrangement.json")
    rec_g = arr.reconstruct_graph(strict=False)
    save_graph(rec_g, outdir / "reconstructed_edges.csv")
    if args.plot and arr.dim >= 2:
        from .viz import plot_arrangement

        plot_arrangement(arr, rec_g, out_path=outdir / "poincare_dancar.png", show_edges=arr.n_nodes <= 40)
    print(
        f"[dancar] Converted {arr.n_nodes} Poincaré ball points (dim={arr.dim}, r={args.radius}) "
        f"to Euclidean DANCAR ({rec_g.n_edges} edges) -> {outdir}"
    )
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    from .viz import plot_arrangement, plot_hub_neighborhoods

    arr = load_arrangement(args.arrangement)
    graph = _resolve_graph(args.graph) if args.graph else None
    if args.hubs:
        if graph is None:
            raise ValueError("--hubs requires --graph <path_or_dataset>.")
        plot_hub_neighborhoods(arr, graph, out_path=args.output)
    else:
        plot_arrangement(arr, graph, out_path=args.output, show_edges=args.edges)
    print(f"[dancar] Saved figure to {args.output}")
    return 0


def _cmd_datasets(args: argparse.Namespace) -> int:
    if args.export:
        src = dataset_path(args.export)
        dst = Path(args.output or src.name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print(f"[dancar] Exported dataset {args.export!r} -> {dst}")
        return 0

    print(f"{'Dataset':18s} {'|V|':>8s} {'|E|':>9s}  Description")
    print("-" * 78)
    for info in list_datasets():
        print(f"{info.name:18s} {info.n_nodes:8d} {info.n_edges:9d}  {info.description}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    repo_docs = Path(__file__).resolve().parents[2] / "docs"
    docs_dir = Path(args.dir) if args.dir else repo_docs
    if not docs_dir.is_dir():
        raise FileNotFoundError(f"Web demo directory not found at {docs_dir}.")

    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    url = f"http://{args.host}:{args.port}/"
    with ThreadingHTTPServer((args.host, args.port), handler) as httpd:
        print(f"[dancar] Serving interactive web demo from {docs_dir} at {url} (Ctrl+C to stop)")
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\n[dancar] Stopped web server.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dancar",
        description="DANCAR: Disk-ANChor ARrangement & Nested Subspace Arrangement for Directed Graphs (ICML 2020)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # fit
    p_fit = sub.add_parser("fit", help="Fit a DANCAR or Disk Embedding arrangement on a directed graph")
    p_fit.add_argument("input", help="Path to graph file (.csv, .csv.gz, .net) or bundled dataset name (e.g. uk, twitter_1000)")
    p_fit.add_argument("-o", "--outdir", default="outputs/run", help="Output directory")
    p_fit.add_argument("--mode", choices=["dancar", "disk"], default="dancar", help="Embedding geometry")
    p_fit.add_argument("-d", "--dim", type=int, default=2, help="Euclidean embedding dimension")
    p_fit.add_argument("--dag-factor", type=float, default=None, help="Optional explicit DAG containment factor")
    p_fit.add_argument("-e", "--epochs", type=int, default=400, help="Number of training epochs")
    p_fit.add_argument("--batch-pos", type=int, default=4096, help="Positive edge mini-batch size")
    p_fit.add_argument("--batch-neg", type=int, default=None, help="Negative pair mini-batch size")
    p_fit.add_argument("-m", "--margin", type=float, default=0.02, help="Hinge loss boundary margin")
    p_fit.add_argument("--lr", type=float, default=5e-2, help="Initial Adam learning rate")
    p_fit.add_argument("--lr-schedule", choices=["cosine", "step", "constant"], default="cosine")
    p_fit.add_argument("--weight-decay", type=float, default=0.0)
    p_fit.add_argument("--lambda-pos", type=float, default=1.0)
    p_fit.add_argument("--lambda-neg", type=float, default=1.0)
    p_fit.add_argument("--lambda-anchor", type=float, default=1.0)
    p_fit.add_argument("--lambda-uniform-radius", type=float, default=0.0)
    p_fit.add_argument("--neg-sampling", choices=["exact", "approx"], default="exact")
    p_fit.add_argument("--validation", "-val", default=None, help="Optional validation/full graph for evaluation")
    p_fit.add_argument("--init", default=None, help="Optional initial arrangement (.csv, .json, .npz)")
    p_fit.add_argument("--eval-every", type=int, default=50, help="Evaluate F1 every N epochs")
    p_fit.add_argument("--device", default="auto", help="PyTorch device ('auto', 'cpu', 'cuda')")
    p_fit.add_argument("--seed", type=int, default=42)
    p_fit.add_argument("-p", "--plot", action="store_true", help="Render PNG plots in output directory")
    p_fit.add_argument("-q", "--quiet", action="store_true", help="Suppress intermediate epoch logs")
    p_fit.set_defaults(func=_cmd_fit)

    # reconstruct
    p_rec = sub.add_parser("reconstruct", help="Reconstruct directed edges from a saved arrangement")
    p_rec.add_argument("arrangement", help="Path to arrangement (.csv, .json, .npz)")
    p_rec.add_argument("-o", "--output", default="reconstructed_edges.csv", help="Output edge CSV path")
    p_rec.add_argument("--non-strict", action="store_true", help="Use <= instead of strict < boundary")
    p_rec.set_defaults(func=_cmd_reconstruct)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Evaluate reconstructed graph or arrangement against ground truth")
    p_eval.add_argument("ground_truth", help="Ground-truth graph path or dataset name")
    p_eval.add_argument("predicted", help="Arrangement (.csv/.json/.npz) or reconstructed edge CSV")
    p_eval.add_argument("--train", default=None, help="Optional training graph for link-prediction mAP/ROC-AUC")
    p_eval.set_defaults(func=_cmd_evaluate)

    # tree
    p_tree = sub.add_parser("tree", help="Exact closed-form R^2 tree embedding (Paper Algorithm 1)")
    p_tree.add_argument("input", help="Directed tree file or dataset")
    p_tree.add_argument("-o", "--outdir", default="outputs/tree", help="Output directory")
    p_tree.add_argument("--root-radius", type=float, default=1.0)
    p_tree.add_argument("-p", "--plot", action="store_true", help="Render 2D arrangement PNG")
    p_tree.set_defaults(func=_cmd_tree)

    # poincare
    p_poin = sub.add_parser("poincare", help="Exact Poincaré ball to Euclidean DANCAR conversion (Paper Prop. 2)")
    p_poin.add_argument("input", help="CSV of Poincaré ball coordinates (N x d, ||x|| < 1)")
    p_poin.add_argument("-r", "--radius", type=float, default=1.0, help="Hyperbolic distance threshold")
    p_poin.add_argument("-o", "--outdir", default="outputs/poincare", help="Output directory")
    p_poin.add_argument("-p", "--plot", action="store_true", help="Render 2D arrangement PNG")
    p_poin.set_defaults(func=_cmd_poincare)

    # plot
    p_plot = sub.add_parser("plot", help="Render 2D arrangement or hub-neighborhood figure")
    p_plot.add_argument("arrangement", help="Path to arrangement (.csv, .json, .npz)")
    p_plot.add_argument("-g", "--graph", default=None, help="Optional target graph for F1 title / edge overlay / hubs")
    p_plot.add_argument("--hubs", action="store_true", help="Plot out-degree and in-degree hub neighborhoods (Fig. 11 C/D)")
    p_plot.add_argument("--edges", action="store_true", help="Overlay TP/FP/FN arrows on small graphs")
    p_plot.add_argument("-o", "--output", default="arrangement.png", help="Output image path")
    p_plot.set_defaults(func=_cmd_plot)

    # datasets
    p_ds = sub.add_parser("datasets", help="List or export bundled public benchmark datasets")
    p_ds.add_argument("--export", default=None, help="Dataset name to copy out")
    p_ds.add_argument("-o", "--output", default=None, help="Destination file path when using --export")
    p_ds.set_defaults(func=_cmd_datasets)

    # serve
    p_srv = sub.add_parser("serve", help="Serve the interactive web demo (docs/) locally")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--dir", default=None, help="Custom docs directory")
    p_srv.add_argument("--open", action="store_true", help="Open browser automatically")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
