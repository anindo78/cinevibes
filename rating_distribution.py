import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from pathlib import Path

CHUNKSIZE = 1_000_000

def compute_rating_distribution(ratings_path: Path) -> pd.DataFrame:
    # Aggregate counts in streaming fashion to avoid loading the full file into memory.
    counts = pd.Series(dtype='float64')

    for chunk in pd.read_csv(ratings_path, usecols=['rating'], chunksize=CHUNKSIZE):
        chunk_counts = chunk['rating'].value_counts()
        counts = counts.add(chunk_counts, fill_value=0)

    counts = counts.sort_index()
    share = counts / counts.sum()

    distribution = pd.DataFrame({
        'count': counts.astype(int),
        'share': share
    })
    distribution.index.name = 'rating'
    return distribution

def plot_distribution(distribution: pd.DataFrame) -> None:
    ax = distribution['share'].plot(kind='bar', color='#4C72B0')
    ax.set_ylabel('Share of ratings')
    ax.set_xlabel('Rating')
    ax.set_title('MovieLens Rating Distribution (Share of Total Ratings)')
    ax.set_ylim(0, distribution['share'].max() * 1.1)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.0%}"))

    for idx, (rating, row) in enumerate(distribution.iterrows()):
        ax.text(idx, row['share'], f"{row['share']:.1%}", ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.show()

def main() -> None:
    ratings_path = Path(__file__).resolve().parent.parent / 'ml-32m' / 'ratings.csv'
    distribution = compute_rating_distribution(ratings_path)
    print(distribution)
    plot_distribution(distribution)


if __name__ == '__main__':
    main()
