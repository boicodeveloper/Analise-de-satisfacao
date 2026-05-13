from transformers import pipeline

# modelo multilíngue
sentiment = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment"
)

# lista de feedbacks
feedbacks = [
    "A aula foi excelente, aprendi muito!",
    "Não gostei, achei confuso.",
    "Foi razoável.",
    "Professor explicou muito bem.",
    "Péssima didática.",
    "Gostei bastante, mas poderia ter mais exemplos.",
    "Não entendi quase nada.",
    "Muito bom, quero mais aulas assim!",
    "Foi ok.",
    "Extremamente frustrante."
]

# relatório final
relatorio = {
    "CRÍTICO": 0,
    "ATENÇÃO": 0,
    "INCERTO": 0,
    "POSITIVO FORTE": 0,
    "POSITIVO": 0
}


# função de classificação
def classificar(texto):

    # análise de sentimento
    r = sentiment(texto)[0]

    label = r["label"]
    score = r["score"]

    # pega a quantidade de estrelas
    estrelas = int(label[0])

    # classificação usando estrelas
    if estrelas <= 2:

        if score >= 0.85:
            categoria = "CRÍTICO"

        elif score >= 0.70:
            categoria = "ATENÇÃO"

        else:
            categoria = "INCERTO"


    elif estrelas >= 4:

        if score >= 0.85:
            categoria = "POSITIVO FORTE"

        elif score >= 0.70:
            categoria = "POSITIVO"

        else:
            categoria = "INCERTO"


    else:
        categoria = "INCERTO"


    return label, score, categoria


# percorre a lista
for texto in feedbacks:

    label, score, categoria = classificar(texto)

    # soma no relatório
    relatorio[categoria] += 1

    # exibe resultado
    print("\n==============================")
    print("Texto:", texto)
    print("Label:", label)
    print("Score:", round(score, 2))
    print("Categoria:", categoria)


# relatório final
print("\n========== RELATÓRIO FINAL ==========")

for categoria, total in relatorio.items():
    print(f"{categoria}: {total}")