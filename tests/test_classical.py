from src.classical.training import make_model


def test_classical_models_learn_controlled_sentences():
    texts = ["excellent product", "wonderful experience", "great quality", "love this", "awful product", "terrible experience", "bad quality", "hate this"]
    labels = ["positive"] * 4 + ["negative"] * 4
    for name, parameter in (("naive_bayes", 1.0), ("svm", 1.0)):
        model = make_model(name, parameter)
        model.fit(texts, labels)
        assert model.predict(["excellent quality", "awful experience"]).tolist() == ["positive", "negative"]
