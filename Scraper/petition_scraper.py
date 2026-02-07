from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.common.exceptions import NoSuchElementException
from bs4 import BeautifulSoup
import pandas as pd
import time

def clean(text):
    return text.replace("\n", " ").replace("\r", "").strip()

# Start Safari
driver = webdriver.Safari()
driver.get("https://petition.parliament.mn/?searchtype=ALL")
time.sleep(4)

# Containers
titles, topics, descriptions, signatures, urls, authors = [], [], [], [], [], []
page_num = 1
seen_urls = set()

while True:
    print(f"📄 Scraping page {page_num}...")
    soup = BeautifulSoup(driver.page_source, "html.parser")
    cards = soup.select("a.pet-item.d-flex.flex-column")

    if not cards:
        print("❌ No petition cards found. Exiting.")
        break

    for card in cards:
        title = clean(card.select_one("div.text-dark.fs-md.hover\\:text-primary.fw-bold").get_text()) if card.select_one("div.text-dark.fs-md.hover\\:text-primary.fw-bold") else ""
        topic = clean(card.select_one("span.fs-xxs.opacity-75.fst-italic").get_text()) if card.select_one("span.fs-xxs.opacity-75.fst-italic") else ""
        description = clean(card.select_one("div.text-dark.flex-grow-0 p").get_text()) if card.select_one("div.text-dark.flex-grow-0 p") else ""
        signature = clean(card.select_one("span.d-flex.align-items-center.gap-2").get_text()) if card.select_one("span.d-flex.align-items-center.gap-2") else ""
        author = clean(card.select_one("p.text-dark strong").get_text()) if card.select_one("p.text-dark strong") else ""

        href = card['href'] if card.has_attr('href') else ""
        full_url = f"https://petition.parliament.mn{href}" if href.startswith("/") else ""

        if title and full_url and full_url not in seen_urls:
            seen_urls.add(full_url)
            titles.append(title)
            topics.append(topic)
            descriptions.append(description)
            signatures.append(signature)
            urls.append(full_url)
            authors.append(author)

    try:
        next_li = driver.find_element(By.XPATH, '//li[contains(@class, "page-item") and contains(., "Дараах")]')
        next_link = next_li.find_element(By.TAG_NAME, "a")
        driver.execute_script("arguments[0].scrollIntoView(true);", next_link)
        driver.execute_script("arguments[0].click();", next_link)
        page_num += 1
        time.sleep(4)
    except NoSuchElementException:
        print("✅ Reached last page. Ending scrape.")
        break

driver.quit()

# Save to CSV
df = pd.DataFrame({
    "Title": titles,
    "Topic": topics,
    "Description": descriptions,
    "Author": authors,
    "Signature Count": signatures,
    "URL": urls
})
df = df.map(lambda x: clean(x) if isinstance(x, str) else x)
df.to_csv("all_petitions_with_authors.csv", index=False, encoding="utf-8-sig")

print(f"✅ Done. Scraped {len(df)} petitions — saved to all_petitions_with_authors.csv")
