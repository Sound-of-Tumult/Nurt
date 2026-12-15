import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse

import feedparser
import requests
from bs4 import BeautifulSoup
from google import genai
from google.genai import types

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
NTFY_TOPIC = os.environ.get("NTFY_TOPIC", "")
APP_URL = os.environ.get("APP_URL", "")

PROFILE_PATH = "taste_profile.json"
FEEDBACK_PATH = "feedback.json"
FEED_PATH = "feed.json"

PRIMARY_MODEL = "gemini-3.8-flash"
FALLBACK_MODEL = "gemini-3.5-flash-lite"

client = genai.Client(api_key=GEMINI_API_KEY)


def load_json(path, default):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return default


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def make_id(url: str) -> str:
    return hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:14]


def get_domain(url: str) -> str:
    try:
        netloc = urlparse(url).netloc.lower()
        return netloc[4:] if netloc.startswith("www.") else netloc
    except Exception:
        return ""


def call_gemini_json(prompt: str):
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.35,
    )
    for model_name in [PRIMARY_MODEL, FALLBACK_MODEL]:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            time.sleep(4)
            return json.loads(resp.text)
        except Exception as e:
            print(f"[WARN] Model {model_name} zwrócił błąd: {e}. Próbuję kolejny...")
            time.sleep(5)
    return None


def extract_article_image(url: str, fallback_img: str = "") -> str:
    """Wyciąga główny obrazek (og:image / twitter:image / miniatura YT) ze strony źródłowej."""
    yt_match = re.search(r"(?:youtube\.com/watch\?v=|youtu\.be/)([a-zA-Z0-9_-]{11})", url)
    if yt_match:
        return f"https://i.ytimg.com/vi/{yt_match.group(1)}/hqdefault.jpg"

    if fallback_img and fallback_img.startswith("http"):
        return fallback_img

    try:
        resp = requests.get(
            url,
            timeout=6,
            headers={"User-Agent": "Mozilla/5.0 (compatible; NurtCurator/1.0)"},
        )
        if resp.status_code != 200:
            return ""
        soup = BeautifulSoup(resp.text[:45000], "html.parser")
        for attr_name, attr_val in [
            ("property", "og:image"),
            ("name", "twitter:image"),
            ("property", "og:image:url"),
        ]:
            tag = soup.find("meta", attrs={attr_name: attr_val})
            content = (tag.get("content") or "").strip() if tag else ""
            if content:
                return urljoin(url, content)
    except Exception:
        pass
    return ""


def discover_rss_on_domain(article_url: str):
    """Sprawdza, czy strona oceniona na 3 posiada kanał RSS/Atom do stałego śledzenia."""
    try:
        parsed = urlparse(article_url)
        home_url = f"{parsed.scheme}://{parsed.netloc}"
        resp = requests.get(
            home_url,
            timeout=7,
            headers={"User-Agent": "Mozilla/5.0 (compatible; NurtCurator/1.0)"},
        )
        if resp.status_code != 200:
            return None
        soup = BeautifulSoup(resp.text, "html.parser")
        for link in soup.find_all("link", rel="alternate"):
            ltype = (link.get("type") or "").lower()
            href = link.get("href")
            if href and ("rss" in ltype or "atom" in ltype or "xml" in ltype):
                return urljoin(home_url, href)
    except Exception as e:
        print(f"[INFO] Brak automatycznego RSS dla {article_url}: {e}")
    return None


def process_feedback_and_plan_queries(profile, feedback):
    """Przetwarza oceny 1-3 oraz tropy dopisane w telefonie i generuje po 2 zapytania na kategorię."""
    processed = set(feedback.get("processed_ids", []))
    new_ratings = [r for r in feedback.get("ratings", []) if r.get("id") not in processed]

    core_domains = set()
    for cat in profile["categories"].values():
        for r_url in cat["rss_feeds"]:
            core_domains.add(get_domain(r_url))

    for r in new_ratings:
        score = int(r.get("score", 2))
        domain = get_domain(r.get("url", ""))
        title = r.get("title", "")
        cat = r.get("category", "art")
        tags = r.get("tags", [])

        if score == 1:
            profile["learned_preferences"]["negative_signals"].append(
                f"[{cat}] Unikaj tematów jak: {title} ({', '.join(tags)})"
            )
            if domain and domain not in core_domains and "youtube.com" not in domain:
                strikes = profile.setdefault("domain_strikes", {})
                strikes[domain] = strikes.get(domain, 0) + 1
                if strikes[domain] >= 2 and domain not in profile["blocked_domains"]:
                    profile["blocked_domains"].append(domain)
                    print(f"[BLOCK] Domena zablokowana po dwóch ocenach 1: {domain}")

        elif score == 2:
            profile["learned_preferences"]["positive_signals"].append(
                f"[{cat}] Trafiony kierunek: {title} ({', '.join(tags)})"
            )

        elif score == 3:
            profile["learned_preferences"]["deep_dive_topics"].append(
                f"[{cat}] Eksploruj głęboko: {title} ({', '.join(tags)})"
            )
            if domain and domain not in core_domains and "youtube.com" not in domain:
                rss_url = discover_rss_on_domain(r.get("url", ""))
                existing_rss = {d["rss"] for d in profile.get("discovered_feeds", [])}
                if rss_url and rss_url not in existing_rss:
                    profile.setdefault("discovered_feeds", []).append(
                        {"category": cat, "rss": rss_url, "domain": domain}
                    )
                    print(f"[DISCOVERY] Podpięto nowy kanał RSS: {rss_url} ({cat})")

        processed.add(r.get("id"))

    prefs = profile["learned_preferences"]
    prefs["positive_signals"] = prefs["positive_signals"][-30:]
    prefs["deep_dive_topics"] = prefs["deep_dive_topics"][-25:]
    prefs["negative_signals"] = prefs["negative_signals"][-25:]
    feedback["processed_ids"] = list(processed)[-500:]

    prompt = f"""
Jesteś strategiem wyszukiwania niszowych informacji kulturalnych i naukowych.
Na podstawie opisu 5 dziedzin, ręcznie dopisanych tropów oraz historii ocen użytkownika wygeneruj po 2 precyzyjne zapytania wyszukiwarkowe
dla każdej z kategorii: art, music, literature, science, film.
REGUŁA POSZERZANIA HORYZONTÓW: {profile.get("horizon_expansion_rule", "")}

OPISY DZIEDZIN:
{json.dumps({k: v["description"] for k, v in profile["categories"].items()}, ensure_ascii=False)}

PRIORYTETOWE TROPY DOPISANE RĘCZNIE W APLIKACJI (+ Trop):
{json.dumps(profile.get("manual_watchlists", {}), ensure_ascii=False)}

TEMATY DO GŁĘBOKIEJ EKSPLORACJI (Ocena 3/3):
{json.dumps(prefs["deep_dive_topics"], ensure_ascii=False)}

DOBRE TROPY (Ocena 2/3):
{json.dumps(prefs["positive_signals"][-12:], ensure_ascii=False)}

CZEGO BEZWZGLĘDNIE UNIKAĆ (Ocena 1/3):
{json.dumps(prefs["negative_signals"], ensure_ascii=False)}

Zwróć wyłącznie obiekt JSON w formacie:
{{
  "queries": {{
    "art": ["zapytanie 1", "zapytanie 2"],
    "music": ["zapytanie 1", "zapytanie 2"],
    "literature": ["zapytanie 1", "zapytanie 2"],
    "science": ["zapytanie 1", "zapytanie 2"],
    "film": ["zapytanie 1", "zapytanie 2"]
  }}
}}
"""
    plan = call_gemini_json(prompt)
    if plan and "queries" in plan:
        return plan["queries"]
    return {k: v["seed_queries"][:2] for k, v in profile["categories"].items()}


def fetch_tavily_candidates(queries_by_cat, blocked_domains, seen_urls):
    candidates = {cat: [] for cat in queries_by_cat}
    if not TAVILY_API_KEY:
        return candidates

    headers = {
        "Authorization": f"Bearer {TAVILY_API_KEY}",
        "Content-Type": "application/json",
    }

    for cat, queries in queries_by_cat.items():
        for q in queries[:2]:
            payload = {
                "query": q,
                "search_depth": "basic",
                "topic": "general",
                "time_range": "week",
                "max_results": 6,
                "exclude_domains": blocked_domains[:150],
            }
            try:
                resp = requests.post(
                    "https://api.tavily.com/search",
                    headers=headers,
                    json=payload,
                    timeout=15,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    for item in data.get("results", []):
                        url = item.get("url", "").strip()
                        if not url or url in seen_urls:
                            continue
                        seen_urls.add(url)
                        origin = "youtube" if "youtube.com" in url or "youtu.be" in url else "web_discovery"
                        candidates[cat].append(
                            {
                                "url": url,
                                "title": item.get("title", ""),
                                "snippet": (item.get("content") or "")[:900],
                                "source": get_domain(url),
                                "origin": origin,
                                "rss_image": "",
                            }
                        )
            except Exception as e:
                print(f"[WARN] Błąd zapytania Tavily '{q}': {e}")
    return candidates


def fetch_rss_candidates(profile, seen_urls):
    candidates = {cat: [] for cat in profile["categories"]}
    blocked = set(profile.get("blocked_domains", []))

    all_feeds = []
    for cat, cfg in profile["categories"].items():
        for r_url in cfg.get("rss_feeds", []):
            all_feeds.append((cat, r_url, "rss_core"))
    for disc in profile.get("discovered_feeds", []):
        all_feeds.append((disc["category"], disc["rss"], "rss_discovered"))

    for cat, feed_url, origin_type in all_feeds:
        try:
            parsed = feedparser.parse(feed_url)
            for entry in parsed.entries[:5]:
                url = entry.get("link", "").strip()
                if not url or url in seen_urls or get_domain(url) in blocked:
                    continue
                seen_urls.add(url)
                summary = BeautifulSoup(
                    entry.get("summary", entry.get("description", "")), "html.parser"
                ).get_text(" ", strip=True)[:900]
                rss_img = ""
                if getattr(entry, "media_content", None):
                    rss_img = entry.media_content[0].get("url", "")
                elif getattr(entry, "media_thumbnail", None):
                    rss_img = entry.media_thumbnail[0].get("url", "")
                is_yt = "youtube.com" in url or "youtu.be" in url
                candidates[cat].append(
                    {
                        "url": url,
                        "title": entry.get("title", ""),
                        "snippet": summary,
                        "source": get_domain(url),
                        "origin": "youtube" if is_yt else origin_type,
                        "rss_image": rss_img,
                    }
                )
        except Exception as e:
            print(f"[WARN] Błąd RSS {feed_url}: {e}")
    return candidates


def curate_category(cat_key, cat_cfg, items, prefs, watchlists, horizon_rule):
    if not items:
        return []

    batch = items[:26]
    prompt = f"""
Jesteś bezkompromisowym kuratorem w dziedzinie: {cat_cfg["label"]}.
ZAKRES DZIEDZINY: {cat_cfg["description"]}
REGUŁA POSZERZANIA HORYZONTÓW: {horizon_rule}

PRIORYTETOWE TROPY UŻYTKOWNIKA (+ Trop):
{json.dumps(watchlists.get(cat_key, []), ensure_ascii=False)}

PREFERENCJE UŻYTKOWNIKA:
- Poszukiwane głębokie tematy (Ocena 3): {json.dumps(prefs["deep_dive_topics"], ensure_ascii=False)}
- Dobre kierunki (Ocena 2): {json.dumps(prefs["positive_signals"][-12:], ensure_ascii=False)}
- BEZWZGLĘDNIE ODRZUĆ (Ocena 1 i zakazy): {json.dumps(prefs["negative_signals"], ensure_ascii=False)}

ZADANIE:
Przejrzyj listę kandydatów i wybierz maksymalnie 5 najbardziej wartościowych, niszowych i świeżych pozycji.
Odrzuć puste strony główne bez konkretnego tekstu, reklamy, politykę oraz komercyjny mainstream.
Dla każdej wybranej pozycji wygeneruj:
- "url": dokładny adres URL z listy wejściowej
- "lang": dwuliterowy kod języka oryginału ("PL", "EN", "FR", "DE" itp.)
- "title_pl": przejrzysty, intrygujący tytuł po polsku
- "summary_pl": konkretny, gęsty merytorycznie wyciąg po polsku (3 zdania: czego dokładnie dotyczy dzieło/odkrycie/tekst i dlaczego jest warte uwagi)
- "tags": tablica 3 precyzyjnych mikro-tagów po polsku

KANDYDACI:
{json.dumps(batch, ensure_ascii=False)}

Zwróć wyłącznie obiekt JSON:
{{
  "selected": [
    {{
      "url": "...",
      "lang": "EN",
      "title_pl": "...",
      "summary_pl": "...",
      "tags": ["...", "...", "..."]
    }}
  ]
}}
"""
    result = call_gemini_json(prompt)
    if not result or "selected" not in result:
        return []

    by_url = {it["url"]: it for it in batch}
    curated = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    for sel in result["selected"]:
        u = sel.get("url")
        if u not in by_url:
            continue
        raw = by_url[u]
        img_url = extract_article_image(u, raw.get("rss_image", ""))
        curated.append(
            {
                "id": make_id(u),
                "category": cat_key,
                "url": u,
                "image": img_url,
                "lang": (sel.get("lang") or "EN").upper()[:2],
                "source": raw["source"],
                "origin": raw["origin"],
                "date": now_iso,
                "title": sel.get("title_pl") or raw["title"],
                "original_title": raw["title"],
                "summary": sel.get("summary_pl", ""),
                "tags": sel.get("tags", [])[:3],
            }
        )
    return curated


def send_ntfy_push(new_articles):
    if not NTFY_TOPIC or not new_articles:
        return

    cat_labels = {
        "art": "Sztuka",
        "music": "Muzyka",
        "literature": "Literatura",
        "science": "Nauka",
        "film": "Film",
    }

    highlights = []
    seen_cats = set()
    for art in new_articles:
        cat = art.get("category")
        if cat not in seen_cats:
            seen_cats.add(cat)
            label = cat_labels.get(cat, cat.capitalize())
            title = art.get("title", "").strip()
            if len(title) > 78:
                title = title[:75] + "..."
            highlights.append(f"• [{label}] {title}")

    hour_utc = datetime.now(timezone.utc).hour
    edition = "Poranny zwiad" if hour_utc < 12 else "Wieczorny zwiad"

    payload = {
        "topic": NTFY_TOPIC,
        "title": f"Nurt · {edition} ({len(new_articles)} nowych)",
        "message": "\n".join(highlights),
        "priority": 3,
        "tags": ["ocean", "newspaper"],
    }

    if APP_URL:
        payload["click"] = APP_URL
        payload["actions"] = [{"action": "view", "label": "Otwórz Nurt", "url": APP_URL}]

    try:
        requests.post("https://ntfy.sh", json=payload, timeout=10)
    except Exception as e:
        print(f"[WARN] Błąd wysyłania powiadomienia ntfy.sh: {e}")


def main():
    profile = load_json(PROFILE_PATH, {})
    feedback = load_json(FEEDBACK_PATH, {"ratings": [], "processed_ids": []})
    existing_feed = load_json(FEED_PATH, {"updated_at": "", "articles": []})

    seen_urls = {a["url"] for a in existing_feed.get("articles", [])}
    queries_by_cat = process_feedback_and_plan_queries(profile, feedback)
    web_candidates = fetch_tavily_candidates(
        queries_by_cat, profile.get("blocked_domains", []), seen_urls
    )
    rss_candidates = fetch_rss_candidates(profile, seen_urls)

    new_articles = []
    watchlists = profile.get("manual_watchlists", {})
    horizon_rule = profile.get("horizon_expansion_rule", "")
    for cat_key, cat_cfg in profile["categories"].items():
        combined = web_candidates.get(cat_key, []) + rss_candidates.get(cat_key, [])
        selected = curate_category(
            cat_key, cat_cfg, combined, profile["learned_preferences"], watchlists, horizon_rule
        )
        new_articles.extend(selected)

    all_articles = new_articles + existing_feed.get("articles", [])
    existing_feed = {
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "discovered_sources_count": len(profile.get("discovered_feeds", [])),
        "articles": all_articles[:250],
    }

    save_json(PROFILE_PATH, profile)
    save_json(FEEDBACK_PATH, feedback)
    save_json(FEED_PATH, existing_feed)
    send_ntfy_push(new_articles)


if __name__ == "__main__":
    main()
