"""Draw the paper's figures as 300-dpi PNGs. Numbers are the ones in the paper's tables."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(sys.argv[1])
BLUE, ORANGE, AQUA, VIOLET = '#257de0', '#f47230', '#00b894', '#6a4ce2'
INK, MUTED, GRID = '#191919', '#666666', '#dddddd'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'], 'font.size': 9,
    'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'xtick.color': MUTED, 'ytick.color': INK,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': 0.6, 'savefig.dpi': 300,
    'savefig.bbox': 'tight', 'savefig.facecolor': 'white', 'hatch.linewidth': 0.6,
})
W = 6.2


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(W, 6.3))
    ax.set_xlim(0, 10.4); ax.set_ylim(0, 13.2); ax.axis('off')
    steps = [
        ('IndicVoices, Tamil portion', '428,239 utterances (read, extempore, conversation)'),
        ('Screening for English switches', '246 English words and phrases in their Tamil-script spellings'),
        ('Code-mixed clip selection', '8,484 candidates (20.78 h); 8,149 clips selected (20.00 h)'),
        ('Roman transcripts drafted from the audio', 'transcription standard of Section 3; published Tamil text not used'),
        ('Speaker-disjoint splits and leakage checks', 'train 4,343 (extended 6,218), validation 853, test 833'),
        ('Fine-tuning', 'Whisper tiny, base, small (full); large-v3-turbo (LoRA)'),
        ('Scoring on the 833 test clips', 'WER, CER and spelling-tolerant WER; common length cap'),
    ]
    x0, bw, bh, gap = 0.4, 6.2, 1.25, 0.6
    y = 13.2 - bh - 0.1
    centres = []
    for title, detail in steps:
        ax.add_patch(FancyBboxPatch((x0, y), bw, bh, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#f3f7fd', ec=BLUE, lw=0.9))
        ax.text(x0 + bw / 2, y + bh * 0.64, title, ha='center', va='center', fontsize=9.5, fontweight='bold', color=INK)
        ax.text(x0 + bw / 2, y + bh * 0.27, detail, ha='center', va='center', fontsize=7.8, color=MUTED)
        centres.append(y)
        y -= bh + gap
    for top in centres[:-1]:
        ax.annotate('', xy=(x0 + bw / 2, top - gap + 0.02), xytext=(x0 + bw / 2, top - 0.02), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9))
    ys = centres[-1]
    ax.add_patch(FancyBboxPatch((7.2, ys), 3.0, bh, boxstyle='round,pad=0.02,rounding_size=0.12', fc='#fff4ee', ec=ORANGE, lw=0.9))
    ax.text(8.7, ys + bh * 0.64, 'Existing systems', ha='center', va='center', fontsize=9.5, fontweight='bold', color=INK)
    ax.text(8.7, ys + bh * 0.27, 'Bodhan Flex, IndicConformer', ha='center', va='center', fontsize=7.8, color=MUTED)
    ax.annotate('', xy=(x0 + bw + 0.04, ys + bh / 2), xytext=(7.16, ys + bh / 2), arrowprops=dict(arrowstyle='-|>', color=MUTED, lw=0.9))
    fig.savefig(OUT / 'fig1_pipeline.png'); plt.close(fig)


def fig_model_size():
    models = ['Tiny', 'Base', 'Small', 'Small + SpecAugment', 'Turbo + LoRA']
    wer = [0.525, 0.450, 0.388, 0.364, 0.311]
    cer = [0.251, 0.199, 0.160, 0.145, 0.119]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.3), sharey=True)
    for ax, vals, name, lim in zip(axes, (wer, cer), ('WER', 'CER'), (0.62, 0.31)):
        ypos = range(len(models))[::-1]
        ax.barh(list(ypos), vals, height=0.56, color=BLUE)
        for yy, v in zip(ypos, vals):
            ax.text(v + lim * 0.015, yy, f'{v:.3f}', va='center', ha='left', fontsize=8.5, color=INK)
        ax.set_yticks(list(ypos)); ax.set_yticklabels(models)
        ax.set_xlim(0, lim); ax.set_xlabel(f'{name} on 833 test clips (lower is better)')
        ax.xaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / 'fig2_model_size.png'); plt.close(fig)


def fig_clip_distribution(clip_wer):
    edges = [i / 10 for i in range(11)]
    labels = [f'{a:.1f}–{b:.1f}' for a, b in zip(edges[:-1], edges[1:])] + ['> 1.0']
    fig, axes = plt.subplots(2, 1, figsize=(W, 3.9), sharex=True, sharey=True)
    for ax, key, name, colour in zip(axes, ('turbo_lora', 'bodhan_flex'), ('Turbo + LoRA (ours)', 'Bodhan Flex, romanised mode'), (BLUE, ORANGE)):
        vals = clip_wer[key]
        counts = [0] * 11
        for v in vals:
            counts[10 if v > 1.0 else min(9, int(v * 10)) if v < 1.0 else 9] += 1
        assert sum(counts) == len(vals)
        ax.bar(range(11), counts, width=0.82, color=colour)
        for i, c in enumerate(counts):
            ax.text(i, c + 4, str(c), ha='center', va='bottom', fontsize=8, color=INK)
        med = sorted(vals)[len(vals) // 2]
        ax.text(0.99, 0.9, f'{name}\nmedian clip WER {med:.2f}', transform=ax.transAxes, ha='right', va='top', fontsize=9, color=INK)
        ax.set_ylabel('Number of clips'); ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
        ax.set_ylim(0, 275)
    axes[1].set_xticks(range(11)); axes[1].set_xticklabels(labels, fontsize=7.6)
    axes[1].set_xlabel('Clip-level WER (word errors in the clip divided by its reference words)')
    fig.tight_layout(h_pad=0.8)
    fig.savefig(OUT / 'fig3_clip_distribution.png'); plt.close(fig)


def fig_thresholds():
    xs = ['Plain WER', 'Tolerant, τ = 0.9', 'Tolerant, τ = 0.8\n(headline)', 'Tolerant, τ = 0.7']
    series = [('Bodhan Flex', [0.539, 0.513, 0.397, 0.352], ORANGE, 's'), ('Turbo + LoRA (ours)', [0.308, 0.288, 0.247, 0.217], BLUE, 'o')]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for name, vals, colour, marker in series:
        ax.plot(range(4), vals, color=colour, lw=2, marker=marker, ms=6, mec='white', mew=1.2)
        for i in (0, 2, 3):
            ax.text(i, vals[i] + 0.022, f'{vals[i]:.3f}', ha='center', va='bottom', fontsize=8.5, color=INK)
        ax.text(3.12, vals[-1], name, ha='left', va='center', fontsize=9, color=INK)
    ax.set_xticks(range(4)); ax.set_xticklabels(xs)
    ax.set_xlim(-0.3, 4.15); ax.set_ylim(0, 0.65); ax.set_ylabel('Error rate on 833 test clips')
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_thresholds.png'); plt.close(fig)


def fig_formalisation():
    groups = ['Reference', 'Turbo + LoRA (ours)', 'Bodhan Flex']
    la, il = [563, 590, 320], [25, 24, 534]
    fig, ax = plt.subplots(figsize=(W * 0.78, 2.7))
    w = 0.34
    b1 = ax.bar([i - w / 2 - 0.02 for i in range(3)], la, width=w, color=AQUA, label='ends in -la (spoken form)')
    b2 = ax.bar([i + w / 2 + 0.02 for i in range(3)], il, width=w, color=VIOLET, hatch='////', edgecolor='white', label='ends in -il (written form)')
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 8, f'{int(r.get_height())}', ha='center', va='bottom', fontsize=8.5, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(groups); ax.set_ylim(0, 760); ax.set_ylabel('Words on 833 test clips')
    ax.yaxis.grid(True, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
    ax.legend(frameon=False, loc='upper left', fontsize=8.5, ncol=2, handlelength=1.6, columnspacing=1.4)
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_formalisation.png'); plt.close(fig)


fig_pipeline(); fig_model_size(); fig_clip_distribution(json.load(open(sys.argv[2]))); fig_thresholds(); fig_formalisation()
print('fonts:', matplotlib.font_manager.findfont('Times New Roman'))
