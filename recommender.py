import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Ler os dados
movies = pd.read_csv("data/movies.csv")
tags = pd.read_csv("data/tags.csv")

# 2. Agrupar tags
tags_grouped = tags.groupby("movieId")["tag"].apply(lambda x: " ".join(x.astype(str))).reset_index()

# 3. Juntar dados
movies = movies.merge(tags_grouped, on="movieId", how="left")
movies["tag"] = movies["tag"].fillna("")

# 4. Criar coluna content
movies["content"] = movies["genres"].str.replace("|", " ", regex=False) + " " + movies["tag"]

# 5. Transformar texto em números
tfidf = TfidfVectorizer(stop_words='english')

tfidf_matrix = tfidf.fit_transform(movies["content"])

print("\nMatriz TF-IDF criada com sucesso!")
print("Formato da matriz:", tfidf_matrix.shape)

# 6. Calcular similaridade
similarity_matrix = cosine_similarity(tfidf_matrix)

print("\nMatriz de similaridade criada!")
print("Formato:", similarity_matrix.shape)

# 7. Teste: pegar um filme
filme_exemplo = "Toy Story (1995)"

# Encontrar índice do filme
indices = pd.Series(movies.index, index=movies["title"]).drop_duplicates()

idx = indices.get(filme_exemplo)

print(f"\nBuscando filmes parecidos com: {filme_exemplo}")

# Pegar similaridades
sim_scores = list(enumerate(similarity_matrix[idx]))

# Ordenar do mais parecido para o menos
sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

# Pegar top 5 (ignorando o próprio filme)
top_filmes = sim_scores[1:6]

print("\nTop 5 recomendações:")

for i, score in top_filmes:
    print(f"{movies.iloc[i]['title']} (similaridade: {round(score, 3)})")