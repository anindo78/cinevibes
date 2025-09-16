import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import re
from collections import defaultdict

def load_movie_metadata(base: Path, target_genres):
    movies = pd.read_csv(base / 'movies.csv')
    year_pattern = re.compile(r'\((\d{4})\)')

    def extract_year(title: str):
        if isinstance(title, str):
            match = year_pattern.search(title)
            if match:
                year = int(match.group(1))
                if 1870 <= year <= 2025:
                    return year
        return np.nan

    movies['year'] = movies['title'].apply(extract_year)
    movies['decade'] = (movies['year'] // 10) * 10
    movies['genres'] = movies['genres'].str.split('|')

    movie_genres = movies.explode('genres')
    movie_genres = movie_genres[
        movie_genres['genres'].notna()
        & (movie_genres['genres'] != '(no genres listed)')
        & movie_genres['genres'].isin(target_genres)
    ]
    movie_genres = movie_genres.dropna(subset=['decade'])
    movie_genres['decade'] = movie_genres['decade'].astype(int)
    return movie_genres[['movieId', 'genres', 'decade']]

def compute_genre_decade_averages(base: Path, target_genres):
    movie_genres = load_movie_metadata(base, target_genres)

    sum_dict = defaultdict(float)
    count_dict = defaultdict(int)

    ratings_path = base / 'ratings.csv'

    for chunk in pd.read_csv(ratings_path, usecols=['movieId', 'rating'], chunksize=1_000_000):
        merged = chunk.merge(movie_genres, on='movieId', how='inner')
        grouped = merged.groupby(['genres', 'decade'])['rating'].agg(['sum', 'count'])
        for (genre, decade), row in grouped.iterrows():
            key = (genre, decade)
            sum_dict[key] += row['sum']
            count_dict[key] += row['count']

    rows = []
    for (genre, decade), total_sum in sum_dict.items():
        count = count_dict[(genre, decade)]
        rows.append({
            'genre': genre,
            'decade': decade,
            'average_rating': total_sum / count,
            'rating_count': count,
        })

    return pd.DataFrame(rows)

def plot_genre_trends(df: pd.DataFrame, target_genres):
    plt.figure(figsize=(10, 6))
    for genre in target_genres:
        subset = df[df['genre'] == genre].sort_values('decade')
        plt.plot(
            subset['decade'],
            subset['average_rating'],
            marker='o',
            label=f"{genre} (n={int(subset['rating_count'].sum()):,})"
        )

    plt.title('Average MovieLens Rating by Decade')
    plt.xlabel('Release decade')
    plt.ylabel('Average rating')
    plt.ylim(3.2, 4.2)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def main():
    base = Path(__file__).resolve().parent.parent / 'ml-32m'
    target_genres = ['Film-Noir', 'War', 'Romance']

    df = compute_genre_decade_averages(base, target_genres)
    print(df.sort_values(['genre', 'decade']))
    plot_genre_trends(df, target_genres)

if __name__ == '__main__':
    main()
