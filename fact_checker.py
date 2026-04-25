import requests
from urllib.parse import quote

NEWSAPI_KEY = "your_key_from_newsapi.org"
GOOGLE_API_KEY = "your_key_from_console.cloud.google.com"
GOOGLE_CX = "your_cx_from_cse.google.com"

def extract_keywords(text, max_words=8):
    """Extract the first 8 meaningful words as search query"""
    words = text.strip().split()
    return " ".join(words[:max_words])

def search_newsapi(query):
    """Search NewsAPI for matching articles"""
    try:
        url = "https://newsapi.org/v2/everything"
        params = {
            "q": quote(query),
            "apiKey": NEWSAPI_KEY,
            "pageSize": 5,
            "language": "en",
            "sortBy": "relevancy"
        }
        response = requests.get(url, params=params, timeout=5)
        data = response.json()

        if data.get("status") == "ok" and data.get("totalResults", 0) > 0:
            articles = data["articles"]
            sources = [a["source"]["name"] for a in articles if a.get("source")]
            titles = [a["title"] for a in articles if a.get("title")]
            return {
                "found": True,
                "count": data["totalResults"],
                "sources": sources[:3],
                "titles": titles[:3]
            }
        return {"found": False, "count": 0, "sources": [], "titles": []}

    except Exception as e:
        print(f"NewsAPI error: {e}")
        return {"found": False, "count": 0, "sources": [], "titles": []}

def search_google(query):
    """Search Google Custom Search for matching results"""
    try:
        url = "https://www.googleapis.com/customsearch/v1"
        params = {
            "q": query,
            "key": GOOGLE_API_KEY,
            "cx": GOOGLE_CX,
            "num": 5
        }
        response = requests.get(url, params=params, timeout=5)
        data = response.json()

        items = data.get("items", [])
        if items:
            trusted_domains = [
                "bbc.com", "reuters.com", "apnews.com", "ndtv.com",
                "thehindu.com", "timesofindia.com", "hindustantimes.com",
                "theguardian.com", "nytimes.com", "washingtonpost.com"
            ]
            trusted_hits = []
            all_links = []

            for item in items:
                link = item.get("link", "")
                all_links.append(link)
                if any(domain in link for domain in trusted_domains):
                    trusted_hits.append(link)

            return {
                "found": True,
                "trusted_count": len(trusted_hits),
                "trusted_sources": trusted_hits[:3],
                "all_links": all_links[:3]
            }
        return {"found": False, "trusted_count": 0, "trusted_sources": [], "all_links": []}

    except Exception as e:
        print(f"Google Search error: {e}")
        return {"found": False, "trusted_count": 0, "trusted_sources": [], "all_links": []}

def verify_news(text):
    """
    Main function — combines NewsAPI + Google results
    Returns a verdict dict
    """
    query = extract_keywords(text)

    news_result = search_newsapi(query)
    google_result = search_google(query)

    # --- Scoring Logic ---
    web_score = 0  # 0 to 100

    # NewsAPI: found at all = +30, every result = +5 more (max +50)
    if news_result["found"]:
        web_score += 30
        web_score += min(news_result["count"] * 2, 20)

    # Google: found = +20, each trusted source = +10 (max +50)
    if google_result["found"]:
        web_score += 20
        web_score += min(google_result["trusted_count"] * 10, 30)

    web_score = min(web_score, 100)

    # --- Final Verdict ---
    if web_score >= 60:
        web_verdict = "VERIFIED"
        verdict_class = "success"
    elif web_score >= 30:
        web_verdict = "PARTIALLY VERIFIED"
        verdict_class = "warning"
    else:
        web_verdict = "NOT VERIFIED ONLINE"
        verdict_class = "danger"

    return {
        "web_verdict": web_verdict,
        "verdict_class": verdict_class,
        "web_score": web_score,
        "news_count": news_result["count"],
        "news_sources": news_result["sources"],
        "news_titles": news_result["titles"],
        "trusted_sources": google_result["trusted_sources"],
        "query_used": query
    }