import argparse
from pathlib import Path

from .pipeline import run_pipeline
from .stability import run_stability
from .corpus import run_corpus_analysis
from .audit import run_metadata_audit
from .modeling import run_adjusted_analysis, run_bootstrap_sensitivity
from .reporting import build_research_report
from .semantic import run_semantic_analysis
from .crossmodal import run_crossmodal_analysis


def main():
    parser = argparse.ArgumentParser(
        prog="aesthetic-lab",
        description="Reproducible computational analysis of image corpora",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze = sub.add_parser("analyze", help="Run image QC and feature extraction")
    analyze.add_argument("--images", required=True)
    analyze.add_argument("--out", required=True)
    analyze.add_argument("--metadata")
    analyze.add_argument("--max-side", type=int, default=1600)

    stability = sub.add_parser("stability", help="Stress-test feature sensitivity")
    stability.add_argument("--images", required=True)
    stability.add_argument("--out", required=True)
    stability.add_argument("--max-side", type=int, default=1600)

    corpus = sub.add_parser("corpus", help="Generate descriptive corpus analysis")
    corpus.add_argument("--features", required=True)
    corpus.add_argument("--out", required=True)

    audit = sub.add_parser("audit", help="Audit metadata and sample composition")
    audit.add_argument("--metadata", required=True)
    audit.add_argument("--out", required=True)
    audit.add_argument("--qc")

    model = sub.add_parser("model", help="Fit exploratory adjusted models")
    model.add_argument("--features", required=True)
    model.add_argument("--metadata", required=True)
    model.add_argument("--out", required=True)
    model.add_argument("--covariates", default="platform,image_type,people,natural_objects,space_type")
    model.add_argument("--min-n", type=int, default=20)

    boot = sub.add_parser("bootstrap", help="Bootstrap adjusted contrasts within aesthetic strata")
    boot.add_argument("--features", required=True)
    boot.add_argument("--metadata", required=True)
    boot.add_argument("--out", required=True)
    boot.add_argument("--covariates", default="platform,image_type,people,natural_objects,space_type")
    boot.add_argument("--n-boot", type=int, default=500)
    boot.add_argument("--seed", type=int, default=20261227)
    boot.add_argument("--min-n", type=int, default=20)

    report = sub.add_parser("report", help="Assemble available outputs into an HTML report")
    report.add_argument("--results", required=True)
    report.add_argument("--out", required=True)
    report.add_argument("--title", default="Aesthetic Lab — корпусный анализ")

    semantic = sub.add_parser("semantic", help="Extract CLIP embeddings and semantic summaries")
    semantic.add_argument("--images", required=True)
    semantic.add_argument("--out", required=True)
    semantic.add_argument("--metadata")
    semantic.add_argument("--model", default="openai/clip-vit-base-patch32")
    semantic.add_argument("--batch-size", type=int, default=8)
    semantic.add_argument("--device", choices=["cpu", "cuda"])
    semantic.add_argument("--max-pair-rows", type=int, default=200000)
    semantic.add_argument("--seed", type=int, default=20261227)

    cross = sub.add_parser("crossmodal", help="Compare low-level visual and CLIP semantic spaces")
    cross.add_argument("--features", required=True, help="image_features.csv")
    cross.add_argument("--semantic-index", required=True, help="semantic_index.csv")
    cross.add_argument("--embeddings", required=True, help="semantic_embeddings.npy")
    cross.add_argument("--out", required=True)
    cross.add_argument("--max-pairs", type=int, default=200000)
    cross.add_argument("--seed", type=int, default=20261227)

    args = parser.parse_args()
    if args.command == "analyze":
        features, qc = run_pipeline(args.images, args.out, args.metadata, args.max_side)
        errors = int((qc.status == "error").sum()) if len(qc) else 0
        print(f"Processed: {len(features)}; errors: {errors}; results: {args.out}")
    elif args.command == "stability":
        values, summary = run_stability(args.images, args.out, args.max_side)
        print(f"Values: {len(values)}; summary rows: {len(summary)}")
    elif args.command == "corpus":
        result = run_corpus_analysis(args.features, args.out)
        print(f"Images: {result['n_images']}; features: {result['n_features']}")
    elif args.command == "audit":
        result = run_metadata_audit(args.metadata, args.out, args.qc)
        print(f"Rows: {result['n_rows']}; warnings: {len(result['warnings'])}")
    elif args.command == "model":
        cov = [x.strip() for x in args.covariates.split(",") if x.strip()]
        result = run_adjusted_analysis(args.features, args.metadata, args.out, cov, args.min_n)
        print(f"Images: {result['n_joined_images']}; features: {result['features_tested']}")
    elif args.command == "bootstrap":
        cov = [x.strip() for x in args.covariates.split(",") if x.strip()]
        result = run_bootstrap_sensitivity(
            args.features, args.metadata, args.out, cov, args.n_boot, args.seed, args.min_n
        )
        print(f"Images: {result['n_joined_images']}; bootstrap replicates: {result['n_boot']}")
    elif args.command == "report":
        result = build_research_report(args.results, args.out, args.title)
        print(f"Available outputs: {', '.join(result['available_outputs'])}")
        print(f"HTML report: {Path(args.out) / 'research_report.html'}")
    elif args.command == "semantic":
        result = run_semantic_analysis(
            args.images, args.out, args.model, args.metadata, args.batch_size,
            args.device, args.max_pair_rows, args.seed
        )
        print(f"Embedded: {result['n_images_embedded']}; errors: {result['n_errors']}")
    elif args.command == "crossmodal":
        result = run_crossmodal_analysis(
            args.features, args.semantic_index, args.embeddings, args.out,
            args.max_pairs, args.seed
        )
        print(f"Images: {result['n_images_common']}; pairs: {result['n_pairs_analyzed']}")
        print(f"Spearman rho: {result['spearman_rho_semantic_vs_visual_similarity']}")
    elif args.command == "audit":
        result = run_metadata_audit(args.metadata, args.out, args.qc)
        print(f"Rows: {result['n_rows']}; warnings: {len(result['warnings'])}")


if __name__ == "__main__":
    main()
