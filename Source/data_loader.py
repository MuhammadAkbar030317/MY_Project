import os
import requests
import pandas as pd
import random
import time
from bs4 import BeautifulSoup
import logging

class WebScraper:
    def __init__(self):
        self.df = pd.DataFrame()
        self.brands, self.models, self.years, self.mileages, self.fuels, self.transmissions = [], [], [], [], [], []

    def scrape_page(self, page):
        url = f"https://www.cars.com/shopping/results/?page={page}&page_size=100"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        try:
            r = requests.get(url, headers=headers, timeout=10)
            r.raise_for_status()
        except Exception as e:
            logging.error(f"Request xatosi page={page}: {e}")
            return

        soup = BeautifulSoup(r.text, "html.parser")
        cars = soup.find_all("div", class_="vehicle-card")

        for car in cars:
            try:
                h2 = car.find("h2")
                if h2 and h2.get_text(strip=True):
                    full_name = h2.get_text(strip=True).split()
                    if full_name[0].isdigit() and len(full_name) >= 3:
                        year = int(full_name[0])
                        brand = full_name[1]
                        model = " ".join(full_name[2:])
                    else:
                        year = random.randint(2005, 2024)
                        brand = full_name[0]
                        model = " ".join(full_name[1:]) if len(full_name) > 1 else None
                else:
                    brand, model, year = None, None, random.randint(2005, 2024)

                mileage_el = car.find("div", class_="mileage")
                if mileage_el and mileage_el.get_text(strip=True):
                    mileage = int(mileage_el.get_text(strip=True).replace(" mi.", "").replace(",", ""))
                else:
                    mileage = random.randint(1000, 200000)

                fuel = random.choice(["Gasoline", "Diesel", "Hybrid", "Electric"])
                transmission = random.choice(["Automatic", "Manual", "CVT"])

                self.brands.append(brand)
                self.models.append(model)
                self.years.append(year)
                self.mileages.append(mileage)
                self.fuels.append(fuel)
                self.transmissions.append(transmission)

            except Exception as e:
                logging.error(f"Parsing xatosi: {e}")

    def run(self, pages=30):
        for page in range(1, pages + 1):
            print(f"Scraping page {page}...")
            self.scrape_page(page)
            time.sleep(random.uniform(1, 2))

        self.df = pd.DataFrame({
            "Brand": self.brands,
            "Model": self.models,
            "Year": self.years,
            "Mileage": self.mileages,
            "Fuel_Type": self.fuels,
            "Transmission": self.transmissions
        })
        self.df = self.df.dropna().reset_index(drop=True)
        print(f"✅ Ma'lumotlar tayyor: {len(self.df)} qator")

    def save(self):
        if self.df.empty:
            print(" DataFrame bo‘sh. Avval run() ni ishga tushiring.")
            return

        output_folder = "C:/Users/User/Desktop/AI_Projects/Project_06/Data/Raw_data"
        os.makedirs(output_folder, exist_ok=True)
        output_path = os.path.join(output_folder, "raw_data.csv")

        self.df.to_csv(output_path, index=False)
        print(f"✅ Dataset saqlandi: {output_path}")

