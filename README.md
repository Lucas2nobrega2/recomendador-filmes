# Recomendador de Filmes

## Descrição

O projeto consiste em um sistema de recomendação de filmes baseado em similaridade de conteúdo.

O usuário informa um filme, e o sistema retorna sugestões de filmes semelhantes com base em:
- gêneros
- tags associadas
- similaridade textual (TF-IDF + Cosine Similarity)

---

## Tecnologias utilizadas

- Python
- Pandas
- Scikit-learn
- Streamlit

---

## Como funciona

1. Os dados são carregados a partir do dataset MovieLens
2. É criada uma coluna combinando gêneros e tags
3. O texto é transformado em vetores com TF-IDF
4. A similaridade entre filmes é calculada com cosine similarity
5. O sistema retorna os filmes mais próximos

---

## Como executar o projeto

### 1. Clonar o repositório

```bash
git clone https://github.com/Lucas2nobrega2/recomendador-filmes.git
cd recomendador-filmes