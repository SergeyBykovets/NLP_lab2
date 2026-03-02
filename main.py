import re
import requests
from bs4 import BeautifulSoup
import spacy
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from collections import Counter

def download_nltk_resources():
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger_eng', quiet=True)

def initialize_nlp_models():
    nlp_spacy = spacy.load("en_core_web_sm")
    porter = PorterStemmer()
    snowball = SnowballStemmer("english")
    lemmatizer = WordNetLemmatizer()
    return nlp_spacy, porter, snowball, lemmatizer

def scrape_job_requirements(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    response = requests.get(url, headers=headers)
    soup = BeautifulSoup(response.text, 'lxml')
    technology_elements = soup.select('nfj-posting-item-tiles span.posting-tag')
    return [elem.get_text(strip=True) for elem in technology_elements]

def protect_phrases(text):
    phrases = {
        r"\bdata science\b": "data_science",
        r"\bmachine learning\b": "machine_learning",
        r"\bdeep learning\b": "deep_learning",
        r"\bnatural language processing\b": "nlp",
        r"\bhugging face\b": "hugging_face",
        r"\bcomputer vision\b": "computer_vision"
    }
    for pattern, replacement in phrases.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    return text

def normalize_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z_\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_text(text):
    return word_tokenize(text)

def remove_stopwords_nltk(tokens):
    stop_words_nltk = set(stopwords.words('english'))
    return [word for word in tokens if word.lower() not in stop_words_nltk and len(word) > 2]

def remove_stopwords_spacy(tokens, nlp_spacy):
    doc = nlp_spacy(" ".join(tokens))
    return [token.text for token in doc if not token.is_stop and len(token.text) > 2]

def get_wordnet_pos(tag):
    if tag.startswith('J'):
        return wordnet.ADJ
    elif tag.startswith('V'):
        return wordnet.VERB
    elif tag.startswith('N'):
        return wordnet.NOUN
    elif tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN

def lemmatize_spacy(tokens, nlp_spacy):
    doc = nlp_spacy(" ".join(tokens))
    lemmas = []
    for token in doc:
        lemma = token.lemma_
        if lemma == "datum":
            lemma = "data"
        lemmas.append(lemma)
    return lemmas

def lemmatize_nltk(tokens, lemmatizer):
    tagged = pos_tag(tokens)
    lemmas = []
    for word, tag in tagged:
        wn_pos = get_wordnet_pos(tag)
        lemma = lemmatizer.lemmatize(word.lower(), pos=wn_pos)
        if lemma == "datum":
            lemma = "data"
        lemmas.append(lemma)
    return lemmas

def get_domain_stopwords_basic():
    return {
        "product", "management", "degree", "team", "experience", "work",
        "year", "years", "skill", "ability", "requirement"
    }


def get_domain_stopwords_extended():
    return {
        "product", "management", "degree", "team", "experience", "work",
        "year", "years", "skill", "ability", "requirement", "good", "great",
        "strong", "knowledge", "understanding", "familiarity", "including",
        "etc", "plus", "preferred", "nice", "bonus", "candidate", "position",
        "role", "job", "company", "offer"
    }


def remove_domain_stopwords(lemmas, domain_stopwords):
    return [word for word in lemmas if word not in domain_stopwords]

def get_top_words(word_list, n=10):
    counter = Counter(word_list)
    return counter.most_common(n)

def print_top_words(top_words, title):

    print(f"\n{title}")
    for i, (word, count) in enumerate(top_words, 1):
        print(f"   {i:2}. {word:20} — {count}")

def main():
    print("Ініціалізація NLP моделей та завантаження ресурсів...")
    download_nltk_resources()
    nlp_spacy, porter, snowball, lemmatizer = initialize_nlp_models()

    url = "https://nofluffjobs.com/pl/NLP"
    print(f"\n1. Отримання даних з {url}")
    raw_reqs = scrape_job_requirements(url)
    print(f"   Отримано {len(raw_reqs)} вимог")

    full_text = " ".join(raw_reqs)
    full_text = protect_phrases(full_text)

    full_text = normalize_text(full_text)

    print("\n2. ТОКЕНІЗАЦІЯ (NLTK word_tokenize)")
    tokens = tokenize_text(full_text)
    print("   Список токенів:")
    print(tokens)

    print("\n3. ВИДАЛЕННЯ СТОП-СЛІВ")

    tokens_nltk = remove_stopwords_nltk(tokens)
    print("\n   Варіант 1: NLTK Stopwords")
    print("   Список токенів:")
    print(tokens_nltk)

    tokens_spacy = remove_stopwords_spacy(tokens, nlp_spacy)
    print("\n   Варіант 2: spaCy Stopwords")
    print("   Список токенів:")
    print(tokens_spacy)

    print("\n4. ЛЕМАТИЗАЦІЯ")

    lemmas_spacy = lemmatize_spacy(tokens_nltk, nlp_spacy)
    print("\n   Варіант 1: spaCy Lemmatization")
    print("   Список лем:")
    print(lemmas_spacy)

    lemmas_nltk = lemmatize_nltk(tokens_nltk, lemmatizer)
    print("\n   Варіант 2: NLTK WordNet Lemmatization")
    print("   Список лем:")
    print(lemmas_nltk)

    print("\n5. ДОМЕННІ СТОП-СЛОВА")

    domain_basic = get_domain_stopwords_basic()
    domain_basic_result = remove_domain_stopwords(lemmas_spacy, domain_basic)
    print("\n   Варіант 1: Базовий набір доменних стоп-слів")
    print("   Список токенів після видалення:")
    print(domain_basic_result)

    domain_extended = get_domain_stopwords_extended()
    domain_extended_result = remove_domain_stopwords(lemmas_spacy, domain_extended)
    print("\n   Варіант 2: Розширений набір доменних стоп-слів")
    print("   Список токенів після видалення:")
    print(domain_extended_result)

    print("\n6. СТЕМІНГ")

    stems_porter_domain = [porter.stem(word) for word in domain_basic_result]
    print("\n   Варіант 1: PorterStemmer (після видалення доменних стоп-слів)")
    print("   Список стемів:")
    print(stems_porter_domain)

    stems_snowball_domain = [snowball.stem(word) for word in domain_basic_result]
    print("\n   Варіант 2: SnowballStemmer (після видалення доменних стоп-слів)")
    print("   Список стемів:")
    print(stems_snowball_domain)

    print("\n7. ФІНАЛЬНІ ТОП-10 СЛІВ")

    top_lemmas = get_top_words(domain_basic_result, 10)
    print_top_words(top_lemmas, "Топ-10 після лематизації та видалення доменних стоп-слів:")

    top_porter = get_top_words(stems_porter_domain, 10)
    print_top_words(top_porter, "Топ-10 після стемінгу - Porter:")

    top_snowball = get_top_words(stems_snowball_domain, 10)
    print_top_words(top_snowball, "Топ-10 після стемінгу - Snowball:")

if __name__ == "__main__":
    main()