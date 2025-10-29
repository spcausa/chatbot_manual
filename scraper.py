import requests
from bs4 import BeautifulSoup
import json

def scrape_page(url):
    response = requests.get(url)
    soup = BeautifulSoup(response.text, 'html.parser')

    # Extract all visible text from paragraph tags
    text = ' '.join([p.get_text() for p in soup.find_all('p')])

    data = {
        "url": url,
        "content": text
    }
    return data


if __name__ == "__main__":
    url = input("Enter webpage URL: ")
    result = scrape_page(url)

    # Save the scraped content to JSON
    with open("page_data.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n✅ Scraped {url}")
    print(f"🗂️  Saved to page_data.json")

