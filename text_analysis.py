"""日本語テキスト分析演習用（1行1文書、UTF-8）。"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import japanize_matplotlib
from janome.tokenizer import Tokenizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.manifold import TSNE
from wordcloud import WordCloud
from IPython.display import display

STOP_WORDS = {'自分','今回','場合','感じ','方','中','上','下','人','時','時間','日','年'}

def upload_text():
    from google.colab import files
    uploaded = files.upload()
    names = [name for name in uploaded if name.lower().endswith('.txt')]
    if len(names) != 1:
        raise ValueError('txtファイルを1つアップロードしてください。')
    return names[0]

def prepare(file_name, extra_stop_words=()):
    documents = [s.strip() for s in Path(file_name).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
    if not documents:
        raise ValueError('文書がありません。')
    tokenizer = Tokenizer()
    stop = STOP_WORDS | set(extra_stop_words)
    tokens = [[t.base_form for t in tokenizer.tokenize(s)
               if t.part_of_speech.split(',')[0] == '名詞'
               and t.base_form not in stop
               and not re.fullmatch(r'[0-9０-９]+|[ぁ-ん]{1,2}', t.base_form)] for s in documents]
    processed = [' '.join(t) for t in tokens]
    if not any(tokens):
        raise ValueError('分析対象の名詞がありません。')
    def vectorize(min_df, max_df):
        v = CountVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, min_df=min_df, max_df=max_df)
        return v, v.fit_transform(processed)
    try:
        v, X = vectorize(2 if len(documents)>=20 else 1, .95)
    except ValueError:
        v, X = vectorize(1, 1.0)
        print('語彙が少ないため出現頻度フィルタを緩和しました。')
    print(f'文書数: {len(documents)} / BoW語彙数: {X.shape[1]}')
    display(pd.DataFrame({'原文':documents[:5], '単語':tokens[:5]}))
    return documents, tokens, X, v.get_feature_names_out()

def word_cloud(tokens, max_words=100):
    freq = Counter(w for doc in tokens for w in doc)
    font = Path(japanize_matplotlib.__file__).parent / 'fonts' / 'ipaexg.ttf'
    cloud = WordCloud(font_path=str(font), width=1000, height=500, background_color='white', max_words=max_words, random_state=42).generate_from_frequencies(freq)
    plt.figure(figsize=(12,6)); plt.imshow(cloud, interpolation='bilinear'); plt.axis('off'); plt.show()
    return freq

def cooccurrence(tokens, top_words=30, min_count=3):
    """共起ネットワークを静止画で表示する。"""
    import networkx as nx
    freq = Counter(w for doc in tokens for w in set(doc))
    common = set(w for w, _ in freq.most_common(top_words))
    pairs = Counter(pair for doc in tokens
                    for pair in combinations(sorted(set(doc) & common), 2))
    G = nx.Graph()
    for (a, b), count in pairs.items():
        if count >= min_count:
            G.add_edge(a, b, weight=count)
    if not G.number_of_edges():
        print("共起がありません。min_countを下げてください。")
        return G
    pos = nx.spring_layout(G, seed=42, weight="weight", iterations=100)
    max_freq = max(freq[w] for w in G)
    max_weight = max(d["weight"] for _, _, d in G.edges(data=True))
    plt.figure(figsize=(12, 9))
    nx.draw_networkx_edges(G, pos, alpha=.4,
        width=[.5 + 4*d["weight"]/max_weight for _, _, d in G.edges(data=True)])
    nx.draw_networkx_nodes(G, pos, node_color="#87cefa", alpha=.85,
        node_size=[300 + 2200*freq[w]/max_freq for w in G])
    nx.draw_networkx_labels(G, pos, font_family="IPAexGothic", font_size=11)
    plt.title("共起ネットワーク")
    plt.axis("off")
    plt.tight_layout()
    plt.show()
    return G

def tfidf(documents, X, words, top_n=10):
    T = TfidfTransformer().fit_transform(X)
    rows=[]
    for i in range(T.shape[0]):
        r=T.getrow(i); order=np.argsort(r.data)[::-1][:top_n]
        rows.append({'document':documents[i], **{f'{j+1}位':f'{words[r.indices[k]]} ({r.data[k]:.3f})' for j,k in enumerate(order)}})
    df=pd.DataFrame(rows); display(df.head(10)); df.to_csv('tfidf_keywords.csv',index=False,encoding='utf-8-sig')
    return T, df

def lda_analysis(documents, X, words, n_topics=10, top_n=10):
    valid=np.asarray(X.getnnz(axis=1)>0).ravel()
    model=LatentDirichletAllocation(n_components=n_topics,max_iter=20,learning_method='batch',random_state=42)
    model.fit(X[valid]); dist=np.full((len(documents),n_topics),np.nan); dist[valid]=model.transform(X[valid])
    names=[f'Topic_{i+1}' for i in range(n_topics)]
    df=pd.DataFrame(dist,columns=names); df.insert(0,'document',documents)
    df.to_csv('document_topic_weights.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(model.components_,index=names,columns=words).to_csv('topic_word_weights.csv',encoding='utf-8-sig')
    display(df.head())
    top=[np.argsort(r)[::-1][:top_n] for r in model.components_]
    display(pd.DataFrame([words[idx] for idx in top],index=names))
    fig,axes=plt.subplots(n_topics,1,figsize=(8,2.6*n_topics),squeeze=False)
    for i,idx in enumerate(top):
        ax=axes[i,0]; ax.barh(words[idx][::-1],model.components_[i,idx][::-1]); ax.set_title(names[i]); ax.set_xlabel('単語の重み')
    plt.tight_layout(); plt.show()
    counts=pd.Series(dist[valid].argmax(axis=1)+1).value_counts().reindex(range(1,n_topics+1),fill_value=0)
    counts.plot.bar(title='主要トピックごとの文書数'); plt.xlabel('主要トピック'); plt.ylabel('文書数'); plt.show()
    return model,df

def visualize_topics(topics):
    """LDAの文書トピック分布をPCA・t-SNEで可視化する。"""
    columns = [c for c in topics.columns if c.startswith("Topic_")]
    valid = topics[columns].notna().all(axis=1)
    result = topics.loc[valid].copy()
    A = result[columns].to_numpy()
    labels = A.argmax(axis=1) + 1
    result["主要トピック"] = labels
    if min(A.shape) < 2:
        print("PCAには2文書・2トピック以上が必要です。")
        return result
    def plot(coords, title, xlabel, ylabel):
        plt.figure(figsize=(8, 6))
        for i in np.unique(labels):
            mask = labels == i
            plt.scatter(coords[mask, 0], coords[mask, 1], label=f"Topic {i}", alpha=.7, color=plt.get_cmap("tab20")((i-1)%20))
        plt.xlabel(xlabel); plt.ylabel(ylabel); plt.title(title)
        plt.legend(); plt.grid(alpha=.3); plt.show()
    pca = PCA(n_components=2)
    coords = pca.fit_transform(A)
    result[["PC1", "PC2"]] = coords
    plot(coords, "PCA Visualization of LDA Topics", f"PC1 ({pca.explained_variance_ratio_[0]:.1%})", f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    print("累積寄与率:", f"{pca.explained_variance_ratio_.sum():.1%}")
    display(pd.DataFrame(pca.components_.T, index=columns, columns=["PC1", "PC2"]).round(3))
    if len(A) >= 3:
        perplexity = min(30, max(5, (len(A)-1)//3), len(A)-1)
        coords = TSNE(n_components=2, perplexity=perplexity, random_state=42, init="pca", learning_rate="auto").fit_transform(A)
        result[["t-SNE 1", "t-SNE 2"]] = coords
        print("perplexity:", perplexity)
        plot(coords, "t-SNE Visualization of LDA Topics", "t-SNE 1", "t-SNE 2")
    else:
        print("t-SNEは3文書以上で実行します。")
    result.to_csv("document_topic_visualization.csv", index=False, encoding="utf-8-sig")
    return result
