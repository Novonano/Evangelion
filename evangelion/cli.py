"""Interface de linha de comando (CLI) do Evangelion."""

from __future__ import annotations

import argparse
from pathlib import Path

from evangelion.router import RecipeRouter


def _has_series_files(folder: Path) -> bool:
    return any(p.is_file() and p.suffix.lower() in {".txt", ".csv", ".xlsx"} for p in folder.iterdir())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Evangelion — Router automático de pré-processamento e algoritmo para coagulação."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="input",
        help="Subpasta com séries temporais de uma receita (ou pasta contendo várias subpastas de receitas).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output",
        help="Pasta onde serão salvos modelo congelado (.pkl), diagnóstico (.json), relatório e gráficos.",
    )
    parser.add_argument(
        "--modo",
        choices=["precisao", "seguro"],
        default="precisao",
        help="Objetivo de decisão: 'precisao' (menor MAE/P90) ou 'seguro' (penaliza atraso/miss).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Mostra todos os pré-processamentos e algoritmos avaliados e a tabela completa de resultados.",
    )
    parser.add_argument(
        "--genetic",
        action="store_true",
        help="Ativa otimização por Algoritmo Genético (só substitui o Router Padrão se vencê-lo nas mesmas normas).",
    )
    parser.add_argument("--pop", type=int, default=48, help="Tamanho da população do Algoritmo Genético (padrão: 48).")
    parser.add_argument("--generations", type=int, default=25, help="Número máximo de gerações do GA (padrão: 25).")
    parser.add_argument("--max-minutes", type=float, default=10.0, help="Limite máximo de tempo do GA em minutos (padrão: 10).")
    parser.add_argument("--seed", type=int, default=42, help="Semente aleatória para reprodutibilidade do GA (padrão: 42).")
    args = parser.parse_args(argv)

    in_path = Path(args.input)
    out_root = Path(args.output)
    router = RecipeRouter(objective_mode=args.modo)

    if _has_series_files(in_path):
        targets = [in_path]
    else:
        targets = sorted([p for p in in_path.iterdir() if p.is_dir() and _has_series_files(p)])

    if not targets:
        raise SystemExit(
            f"Nenhuma série temporal encontrada em '{in_path}'. Coloque os arquivos (.txt/.csv/.xlsx) "
            f"em '{in_path}/MinhaReceita/' e execute novamente."
        )

    for folder in targets:
        out_dir = out_root / folder.name
        mode_tag = f"modo={args.modo}, genetic={'ON' if args.genetic else 'OFF'}"
        print(f"\n=== Evangelion: processando receita '{folder.name}' ({mode_tag}) ===", flush=True)
        bundle = router.route_folder(
            folder,
            out_dir,
            show_all=args.all,
            use_genetic=args.genetic,
            ga_pop=args.pop,
            ga_generations=args.generations,
            ga_max_minutes=args.max_minutes,
            ga_seed=args.seed,
        )
        win = next(c for c in bundle.ranking if c.candidate_id == bundle.winner_id)

        if args.all:
            print("\n  --- Ranking Completo de Todos os Candidatos Avaliados (Mesmas Normas) ---")
            header = (
                f"  {'Pos':>3s}  {'Origem':13s} {'Candidato':36s} {'Pré-processamento':24s} "
                f"{'Score':>6s} {'MAE':>6s} {'Viés':>7s} {'MAE-2m':>7s} {'P90':>6s} {'<=1m':>5s} {'Miss':>5s} {'Pen':>6s}"
            )
            print(header)
            print("  " + "-" * (len(header) - 2))
            for pos, c in enumerate(bundle.ranking, start=1):
                star = " ★" if c.candidate_id == bundle.winner_id else ""
                print(
                    f"  {pos:3d}  {c.source:13s} {c.candidate_id:36s} {c.prep_name[:24]:24s} "
                    f"{c.composite_score:6.2f} {c.mae_alarm:6.2f} {c.bias:+7.2f} {c.mae_h2:7.2f} "
                    f"{c.p90_err:6.2f} {c.within_1m_pct:4.0f}% {c.miss_pct:4.0f}% {c.penalized_err:6.2f}{star}"
                )
            print("")

        print(f"  Canal primário : {bundle.profile.primary_channel} (CV={bundle.profile.primary_cv_at_cut_pct:.2f}%)")
        print(f"  Validação      : {bundle.profile.validation_mode} (n={bundle.profile.n_trials}, dias={bundle.profile.n_days})")
        print(f"  Origem vencedor: {bundle.winner_source}")
        print(f"  Vencedor       : {bundle.winner_id}")
        if bundle.genetic_summary is not None:
            gs = bundle.genetic_summary
            print(
                f"  Comparativo    : Router Padrão={bundle.router_best_id} (score={bundle.router_best_score:.2f}) "
                f"vs Melhor Genético={gs['best_ga_id']} (score={gs['best_ga_score']:.2f}, {gs['total_unique_evaluated']} genomas em {gs['elapsed_sec']:.1f}s)"
            )
        print(
            f"  Desempenho     : MAE={win.mae_alarm:.2f}m | h2={win.mae_h2:.2f}m | P90={win.p90_err:.2f}m "
            f"| <=1m={win.within_1m_pct:.0f}% | miss={win.miss_pct:.0f}% | Score={win.composite_score:.2f}"
        )
        print(f"  Superou relógio: {'SIM' if bundle.beat_fixed_clock else 'NÃO'}")
        if bundle.alerts:
            for a in bundle.alerts:
                print(f"  [Aviso] {a}")
        print(f"  Saída salva em : {out_dir}")


if __name__ == "__main__":
    main()
