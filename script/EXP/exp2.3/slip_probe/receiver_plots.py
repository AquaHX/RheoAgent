"""Static diagnostics for receiver-mass probe outputs."""
from pathlib import Path
import csv
import numpy as np


def plot_simulation(root: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root = Path(root)
    dirs = sorted(root.glob("lambda_*/"))
    if not dirs:
        return
    fig, (ax, axd) = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    for directory in dirs:
        with (directory / "process.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        rows = [r for r in rows if float(r["time_since_spin_end_s"]) >= 0]
        if not rows:
            continue
        t = np.array([float(r["time_since_spin_end_s"]) for r in rows])
        y = np.array([float(r["receiver_mass_pct"]) for r in rows])
        order = np.argsort(t)
        t, y = t[order], y[order]
        label = directory.name.removeprefix("lambda_") + " m"
        ax.plot(t, y, label=label)
        if len(t) > 2:
            axd.plot(t, np.gradient(y, t), label=label)
    ax.set_ylabel("receiver mass (% initial)")
    axd.set_ylabel("d mass / dt (%/s)")
    axd.set_xlabel("time after spin end (s)")
    ax.grid(True, alpha=.25); axd.grid(True, alpha=.25)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(root / "simulation_receiver_mass.png", dpi=160)
    plt.close(fig)


def plot_fit(root, simulations, repeats, report):
    """Raw overlays, aligned best candidate, window slopes, and lambda profile."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from scipy.interpolate import PchipInterpolator
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    raw, aligned, slopes, profile = axes.flat
    for sim in simulations:
        raw.plot(sim['t'], sim['y'], label=f"sim {sim['lambda_m']:g} m", alpha=.7)
    for i, (t, y) in enumerate(repeats):
        raw.plot(t, y, ':', color=f'C{i}', lw=2, label=f'real {i+1}')
    raw.set_title('Unaligned post-stop curves')
    best = report['best']
    sim = next(s for s in simulations if s['lambda_m'] == best['lambda_m'])
    f = PchipInterpolator(sim['t'], sim['y'], extrapolate=False)
    grid = np.linspace(*report['comparison_window_s'], 301)
    for i, ((t, y), repeat) in enumerate(zip(repeats, best['repeats'])):
        real = PchipInterpolator(t, y, extrapolate=False)(grid)
        predicted = f(grid+repeat['delta_t_s'])
        aligned.plot(grid, real, color=f'C{i}', label=f'real {i+1}')
        aligned.plot(grid, predicted, '--', color=f'C{i}', label=f"sim delta={repeat['delta_t_s']:+.2f}s")
        rf, sf = repeat['real_features']['slope'], repeat['simulation_features']['slope']
        keys = list(rf)
        x = np.arange(len(keys)) + (i-1)*.24
        slopes.plot(x, [rf[k] for k in keys], 'o', color=f'C{i}', label=f'real {i+1}')
        slopes.plot(x, [sf[k] for k in keys], 'x', color=f'C{i}', label=f'sim {i+1}')
    slopes.set_xticks(np.arange(len(keys)), [k.removeprefix('slope_').removesuffix('_pct_per_s') for k in keys])
    slopes.set(xlabel='slope window (s)', ylabel='mass slope (% initial / s)', title='Best candidate: interval slopes')
    candidates = sorted(report['candidates'], key=lambda r: r['lambda_m'])
    profile.plot([r['lambda_m'] for r in candidates], [r['loss'] for r in candidates], 'o-')
    profile.axhline(best['loss']+report['support_loss_tolerance'], ls=':', color='gray', label='sensitivity tolerance')
    profile.set(xlabel='slip length (m)', ylabel='joint loss', title='Profile loss (not confidence interval)')
    aligned.set_title(f"Aligned best candidate: lambda={best['lambda_m']:g} m")
    for ax in (raw, aligned):
        ax.set(xlabel='time after stop (s)', ylabel='receiver mass (% initial)')
    for ax in axes.flat:
        ax.grid(alpha=.25)
        ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(Path(root)/'fit_curves.png', dpi=160)
    plt.close(fig)


def plot_landing_plan(root, plan):
    """Landing-plane samples and candidate receiving apertures for each material."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle
    entries = list(plan['materials'].items())
    fig, axes = plt.subplots(int(np.ceil(len(entries)/2)), 2, figsize=(12, 4*int(np.ceil(len(entries)/2))), squeeze=False)
    for ax, (name, item) in zip(axes.flat, entries):
        data = np.load(Path(item['preflight_metadata']).parent/'landing_crossings.npz')
        points, lanes = data['points_xz'], data['lane']
        if len(points):
            ax.scatter(points[:,0], points[:,1], c=lanes, cmap='viridis', s=2, alpha=.35, rasterized=True)
            center = item['target_pos'][::2]
            ax.add_patch(Circle(center, item['receiver_radius_m'], fill=False, ec='red', lw=2))
            ax.plot(*center, '+', color='red')
        state = 'fits sampled stream' if item['coverage_ok'] else item.get('reason','aperture too small')
        ax.set(title=f'{name}\n{state}', xlabel='world x (m)', ylabel='world z (m)', aspect='equal')
        ax.grid(alpha=.2)
    for ax in axes.flat[len(entries):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(Path(root)/'landing_positions.png', dpi=160)
    plt.close(fig)
