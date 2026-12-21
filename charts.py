from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

def compare(table, labels, name):
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for j, (label, color) in enumerate(zip(labels, ['#35567e','#bb4f29'])):
        bars = ax.barh(y + (j-.5)*.38, table.iloc[:,j], height=.34,
                       label=label, color=color)
        ax.bar_label(bars, fmt='%.1f', padding=4)
    ax.set_yticks(y, table.index)
    ax.invert_yaxis()
    ax.set_xlim(0,table.iloc[:,:2].max().max()*1.2)
    ax.set_xlabel('Доля вопросов с маркером, %')
    ax.spines[['top','right','left']].set_visible(False)
    ax.legend(frameon=False,loc='lower right')
    fig.tight_layout()
    Path('figures').mkdir(exist_ok=True)
    fig.savefig(f'figures/{name}.png',dpi=150)
    plt.show()
