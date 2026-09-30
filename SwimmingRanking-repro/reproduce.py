"""Run the analysis and generate figures from the bundled data offline."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLBACKEND', 'Agg')


def run(script, *args):
    subprocess.run([sys.executable, str(ROOT / 'scripts' / script), *args],
                   cwd=ROOT, check=True)


def main():
    run('process_data.py', '--datasets', 'cohort_2027')
    run('delta_pi_analysis.py', '--datasets', 'cohort_2027',
        '--snapshot-date', '2026-08-17', '--top-events', '4',
        '--swimmer-impact', '--output-name', 'manuscript_event_gaps')
    run('rerank_top4_record_equivalent_scy.py', '--scale', 'us_open',
        '--pi-cap', '1000000000', '--min-events', '4', '--suffix', '_manuscript')
    ranking = ROOT / 'data/rankings/class_2027_top4_record_equivalent_scy_reranking_manuscript.csv'
    run('plot_median_rank_shift_by_percentile.py', '--input', str(ranking),
        '--stat', 'median', '--stem', 'percentile_change')
    plots = ROOT / 'output/Plots'
    plots.mkdir(parents=True, exist_ok=True)
    event_dir = ROOT / 'data/processed/audit/manuscript_event_gaps'
    for path in event_dir.glob('*.png'):
        shutil.copy2(path, plots / path.name)
    shutil.copy2(ROOT / 'data/rankings/percentile_change.png', plots / 'percentile_change.png')
    # Assemble the two regenerated matrix panels side by side.
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 7))
    for ax, gender in zip(axes, ['M', 'F']):
        ax.imshow(plt.imread(plots / f'delta_pi_matrix_{gender}.png'))
        ax.axis('off')
    fig.tight_layout(pad=0)
    fig.savefig(plots / 'COMBINED_delta_pi_matrix.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('Complete: output/Plots/ contains generated figures; analysis tables are under data/.')


if __name__ == '__main__':
    main()
