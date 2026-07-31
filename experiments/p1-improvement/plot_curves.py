"""Parse log_<tag>.txt files (written by run_experiment.py) and plot training curves."""
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

EPOCH_RE = re.compile(
    r'Epoch \[(\d+)/(\d+)\] train_loss=([\d.]+) train_acc=([\d.]+) '
    r'valid_loss=([\d.]+) valid_acc=([\d.]+)'
)


def parse_log(path):
    epochs, tr_loss, tr_acc, va_loss, va_acc = [], [], [], [], []
    with open(path, encoding='utf-8') as f:
        for line in f:
            m = EPOCH_RE.search(line)
            if m:
                epochs.append(int(m.group(1)))
                tr_loss.append(float(m.group(3)))
                tr_acc.append(float(m.group(4)))
                va_loss.append(float(m.group(5)))
                va_acc.append(float(m.group(6)))
    return epochs, tr_loss, tr_acc, va_loss, va_acc


def plot_one(tag, title, out_png):
    epochs, tr_loss, tr_acc, va_loss, va_acc = parse_log(f'log_{tag}.txt')
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(epochs, tr_loss, label='train loss')
    axes[0].plot(epochs, va_loss, label='valid loss')
    axes[0].set_xlabel('epoch')
    axes[0].set_ylabel('loss')
    axes[0].set_title(f'{title} — loss')
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, [a * 100 for a in tr_acc], label='train acc')
    axes[1].plot(epochs, [a * 100 for a in va_acc], label='valid acc')
    axes[1].set_xlabel('epoch')
    axes[1].set_ylabel('accuracy (%)')
    axes[1].set_title(f'{title} — accuracy')
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print('wrote', out_png)


def plot_ladder_bar(rows, out_png):
    tags = [r[0] for r in rows]
    accs = [r[1] * 100 for r in rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(range(len(tags)), accs, color='#4C78A8')
    ax.set_xticks(range(len(tags)))
    ax.set_xticklabels(tags, rotation=30, ha='right')
    ax.set_ylabel('test accuracy (%)')
    ax.axhline(92.0, color='red', linestyle='--', linewidth=1, label='92% target')
    ax.set_ylim(80, 100)
    ax.set_title('CIFAR-10 improvement ladder (test accuracy)')
    ax.legend()
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, a + 0.3, f'{a:.2f}', ha='center', fontsize=9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=140)
    plt.close(fig)
    print('wrote', out_png)


if __name__ == '__main__':
    plot_one('rung0a_baseline_exact', 'Baseline (Better_CNN, notebook-exact, 84.5%→85.5% repro)',
              'curve_baseline_rung0a.png')
    plot_one('rung6_final_90ep', 'Final best (ResNet18-CIFAR, full recipe, 90ep)',
              'curve_final_rung6.png')

    ladder_rows = [
        ('0a baseline\n(exact repro)', 0.8550),
        ('0b baseline\n(40ep anchor)', 0.8462),
        ('1 +normalize', 0.8489),
        ('2 +augment', 0.8543),
        ('3 +ResNet18', 0.8987),
        ('4 +cosine LR\n+warmup', 0.9286),
        ('5 +label\nsmoothing', 0.9301),
        ('6 final\n(90ep budget)', 0.9437),
    ]
    plot_ladder_bar(ladder_rows, 'ladder_bar_chart.png')
